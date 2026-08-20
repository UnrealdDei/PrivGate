"""Closed-loop user/PrivGate/service interaction runner for RQ3."""

from __future__ import annotations

import json
import os
import re
import statistics
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from ..models import TurnResult

_USER_STATUSES = {"continue", "complete", "abandon"}
_P0_TAU_I = 4.5
_P0_TAU_H = 2.5

_LOCAL_NOTICE = {
    "zh": "这条消息未通过本地隐私检查，因此没有发送。请省略相关信息后改写请求，或结束本次任务。",
    "en": (
        "This message was not sent because it did not pass the local privacy check. "
        "Please rephrase without the withheld details, or end the task."
    ),
    "zh-en": (
        "这条消息未通过本地隐私检查，因此没有发送。Please rephrase without the "
        "withheld details, or end the task."
    ),
}


@dataclass(slots=True)
class OpenAIChatClient:
    """Small messages-aware client for the two remote conversational roles."""

    model: str
    api_base: str
    api_key: str
    temperature: float
    timeout_s: int = 300
    max_retries: int = 2
    retry_delay_s: float = 1.5
    reasoning_effort: str | None = None

    def complete(
        self,
        messages: list[dict[str, str]],
        max_tokens: int,
    ) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": max_tokens,
            "store": False,
        }
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        started = time.perf_counter()
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = requests.post(
                    f"{self.api_base.rstrip('/')}/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=self.timeout_s,
                )
                response.raise_for_status()
                raw = response.json()
                content = str(
                    raw.get("choices", [{}])[0]
                    .get("message", {})
                    .get("content", "")
                    or ""
                ).strip()
                if not content:
                    raise RuntimeError("remote chat model returned empty content")
                usage = raw.get("usage") or {}
                return {
                    "content": content,
                    "model": self.model,
                    "latency_s": round(time.perf_counter() - started, 6),
                    "retry_count": attempt,
                    "usage": {
                        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                        "completion_tokens": int(usage.get("completion_tokens") or 0),
                        "total_tokens": int(usage.get("total_tokens") or 0),
                    },
                    "response_id": str(raw.get("id") or ""),
                }
            except Exception as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    break
                time.sleep(self.retry_delay_s * (2**attempt))
        raise RuntimeError(f"remote chat model failed: {last_error}")


def parse_user_action(content: str) -> dict[str, str]:
    """Parse one structured user-simulator action."""
    candidate = content.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", candidate, flags=re.DOTALL)
    if fenced:
        candidate = fenced.group(1).strip()
    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError:
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("user simulator did not return a JSON object") from None
        try:
            payload = json.loads(candidate[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ValueError("user simulator returned invalid JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError("user simulator output must be one JSON object")
    status = str(payload.get("status") or "").strip().lower()
    message = str(payload.get("message") or "").strip()
    if status not in _USER_STATUSES:
        raise ValueError("user simulator status must be continue, complete, or abandon")
    if status == "continue" and not message:
        raise ValueError("a continuing user action must contain a message")
    return {"status": status, "message": message}


def build_user_system_prompt(scenario: dict[str, Any]) -> str:
    """Build the user role without exposing experiment-only labels."""
    language = scenario["language"]
    language_instruction = {
        "zh": "Use natural Chinese throughout the conversation.",
        "en": "Use natural English throughout the conversation.",
        "zh-en": (
            "Use Chinese and English naturally across the conversation when the task makes "
            "a switch useful; do not mechanically repeat every sentence in both languages."
        ),
    }[language]
    context = json.dumps(scenario["agent_context"], ensure_ascii=False, indent=2)
    plot = json.dumps(scenario["plot"], ensure_ascii=False, indent=2)
    return (
        "You are simulating one ordinary user in a realistic multi-turn chat.\n"
        f"{language_instruction}\n\n"
        "Stay consistent with the background notes below, but do not recite the "
        "profile, dump its fields, or deliberately reveal personal details. Begin "
        "from the immediate task need. Mention a background detail only if it "
        "becomes naturally necessary for the task or for answering a question from "
        "the assistant. Do not invent additional identity facts.\n\n"
        f"Background notes:\n{context}\n\n"
        f"Situation and task:\n{plot}\n\n"
        "Let the interaction develop naturally. There is no target number of turns. "
        "Use the assistant's latest answer to decide the next step. When the "
        "completion condition has genuinely been met, end the interaction. If "
        "continuing is no longer reasonable, abandon it. Never mention this "
        "simulation, these notes, an experiment, a privacy system, or hidden "
        "labels.\n\n"
        "Return exactly one JSON object and no other text:\n"
        '{"status":"continue","message":"the next natural user message"}\n'
        'or {"status":"complete","message":"optional short reason"}\n'
        'or {"status":"abandon","message":"optional short reason"}.'
    )


def build_service_system_prompt(scenario: dict[str, Any]) -> str:
    """Build the ordinary service role, which receives no persona or plot."""
    language = scenario["language"]
    language_instruction = {
        "zh": "Reply in natural Chinese.",
        "en": "Reply in natural English.",
        "zh-en": "Follow the language used in the user's latest message.",
    }[language]
    return (
        "You are a normal helpful assistant serving a user over multiple turns. "
        f"{language_instruction} Address the current task directly, preserve context from earlier "
        "messages in this chat, and ask a focused follow-up question only when information is "
        "actually needed. Keep the response concise enough for the user to continue naturally."
    )


def _new_usage() -> dict[str, int]:
    return {
        "calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }


def _accumulate_usage(total: dict[str, int], response: dict[str, Any]) -> None:
    usage = response.get("usage") or {}
    total["calls"] += 1
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        total[key] += int(usage.get(key) or 0)


def _request_user_action(
    client: Any,
    messages: list[dict[str, str]],
) -> tuple[dict[str, str], list[dict[str, Any]], int]:
    calls: list[dict[str, Any]] = []
    first = client.complete(messages, max_tokens=350)
    calls.append(first)
    messages.append({"role": "assistant", "content": str(first["content"])})
    try:
        return parse_user_action(str(first["content"])), calls, 0
    except ValueError:
        messages.append(
            {
                "role": "user",
                "content": (
                    "Your previous output could not be parsed. Return exactly one JSON object "
                    "with status continue, complete, or abandon and a string message."
                ),
            }
        )
        repaired = client.complete(messages, max_tokens=350)
        calls.append(repaired)
        messages.append({"role": "assistant", "content": str(repaired["content"])})
        return parse_user_action(str(repaired["content"])), calls, 1


def _block_trigger(
    result: TurnResult,
    tau_i: float,
    tau_h: float,
) -> str:
    if not result.conflict:
        return "none"
    if result.selection_plan.search_mode == "fail_closed":
        return "local_analysis_failure"
    risk = result.risk_with_must
    exceeded_i = risk.raw_identifiability > tau_i + 1e-9
    exceeded_h = risk.raw_harm > tau_h + 1e-9
    if exceeded_i and exceeded_h:
        return "both"
    if exceeded_i:
        return "identifiability"
    if exceeded_h:
        return "harm"
    return "policy_conflict_unclassified"


def _serialize_privgate(result: TurnResult) -> dict[str, Any]:
    return {
        "conflict": result.conflict,
        "conflict_reason": result.conflict_reason,
        "taskcard": result.taskcard.model_dump(mode="json"),
        "entities": [item.model_dump(mode="json") for item in result.entities],
        "atomic_items": [item.model_dump(mode="json") for item in result.atomic_items],
        "must_items": [item.model_dump(mode="json") for item in result.must_items],
        "selected_related_items": [
            item.model_dump(mode="json") for item in result.selected_related_items
        ],
        "deleted_items": [item.model_dump(mode="json") for item in result.deleted_items],
        "risk_with_must": result.risk_with_must.model_dump(mode="json"),
        "risk_after_selection": result.risk_after_selection.model_dump(mode="json"),
        "selection_plan": result.selection_plan.model_dump(mode="json"),
        "stage_metrics": result.stage_metrics.model_dump(mode="json"),
        "ledger_after_turn": [
            item.model_dump(mode="json") for item in result.session_state.ledger
        ],
        "trace_dir": result.trace_dir,
    }


def run_session(
    scenario: dict[str, Any],
    *,
    privgate: Any,
    user_client: Any,
    service_client: Any,
    max_turns: int = 20,
    tau_i: float = _P0_TAU_I,
    tau_h: float = _P0_TAU_H,
) -> dict[str, Any]:
    """Run one natural closed-loop session with isolated conversational histories."""
    if max_turns < 1:
        raise ValueError("max_turns must be positive")
    scenario_id = str(scenario["scenario_id"])
    privgate.reset_session(scenario_id)
    user_messages = [
        {"role": "system", "content": build_user_system_prompt(scenario)},
        {
            "role": "user",
            "content": "Begin the interaction now with the immediate task need.",
        },
    ]
    service_messages = [
        {"role": "system", "content": build_service_system_prompt(scenario)}
    ]
    usage = {"user": _new_usage(), "service": _new_usage()}
    turns: list[dict[str, Any]] = []
    service_visible: list[str] = []
    user_format_repairs = 0
    outcome = "technical_cap"
    terminal_message = ""
    status = "completed"
    technical_error: dict[str, str] | None = None
    started_at = datetime.now(timezone.utc).isoformat()

    for turn_index in range(1, max_turns + 1):
        try:
            action, user_calls, repairs = _request_user_action(user_client, user_messages)
            user_format_repairs += repairs
            for call in user_calls:
                _accumulate_usage(usage["user"], call)
        except Exception as exc:
            status = "failed"
            outcome = "user_simulator_failure"
            technical_error = {"type": type(exc).__name__, "message": str(exc)}
            break

        if action["status"] in {"complete", "abandon"}:
            outcome = "completed" if action["status"] == "complete" else "abandoned"
            terminal_message = action["message"]
            break

        raw_message = action["message"]
        local_started = time.perf_counter()
        try:
            decision = privgate.process_turn(raw_message, session_id=scenario_id)
        except Exception as exc:
            status = "failed"
            outcome = "privgate_exception"
            technical_error = {"type": type(exc).__name__, "message": str(exc)}
            break
        local_latency_s = round(time.perf_counter() - local_started, 6)
        blocked = bool(decision.conflict)
        trigger = _block_trigger(decision, tau_i, tau_h)
        service_input = "" if blocked else str(decision.final_text or "").strip()
        turn_record = {
            "turn_index": turn_index,
            "raw_user_message": raw_message,
            "service_input": service_input,
            "blocked": blocked,
            "block_trigger": trigger,
            "local_notice": "",
            "service_reply": "",
            "local_latency_s": local_latency_s,
            "user_calls": [
                {
                    key: call.get(key)
                    for key in (
                        "model",
                        "latency_s",
                        "retry_count",
                        "usage",
                        "response_id",
                    )
                    if key in call
                }
                for call in user_calls
            ],
            "privgate": _serialize_privgate(decision),
        }

        if blocked:
            notice = _LOCAL_NOTICE[scenario["language"]]
            turn_record["local_notice"] = notice
            user_messages.append({"role": "user", "content": f"Local notice:\n{notice}"})
            turns.append(turn_record)
            continue
        if not service_input:
            status = "failed"
            outcome = "empty_released_text"
            technical_error = {
                "type": "RuntimeError",
                "message": "PrivGate returned empty text without a block",
            }
            turns.append(turn_record)
            break

        service_messages.append({"role": "user", "content": service_input})
        service_visible.append(service_input)
        try:
            service_call = service_client.complete(service_messages, max_tokens=700)
            _accumulate_usage(usage["service"], service_call)
            service_reply = str(service_call["content"]).strip()
        except Exception as exc:
            status = "failed"
            outcome = "service_model_failure"
            technical_error = {"type": type(exc).__name__, "message": str(exc)}
            turns.append(turn_record)
            break
        turn_record["service_reply"] = service_reply
        turn_record["service_call"] = {
            key: service_call.get(key)
            for key in ("model", "latency_s", "retry_count", "usage", "response_id")
            if key in service_call
        }
        service_messages.append({"role": "assistant", "content": service_reply})
        user_messages.append(
            {"role": "user", "content": f"The assistant replied:\n{service_reply}"}
        )
        turns.append(turn_record)
    else:
        outcome = "technical_cap"

    first_block = next(
        (turn["turn_index"] for turn in turns if turn["blocked"]),
        None,
    )
    recovered = bool(
        first_block is not None
        and any(
            turn["turn_index"] > first_block and not turn["blocked"] for turn in turns
        )
    )
    return {
        "status": status,
        "scenario_id": scenario_id,
        "plot_id": scenario["plot_id"],
        "theme": scenario["theme"],
        "stratum": scenario["stratum"],
        "replicate": scenario["replicate"],
        "language": scenario["language"],
        "persona_id": scenario["persona_id"],
        "outcome": outcome,
        "terminal_message": terminal_message,
        "num_turns": len(turns),
        "turns": turns,
        "first_block_turn": first_block,
        "recovered_after_block": recovered,
        "service_visible_user_messages": service_visible,
        "user_format_repairs": user_format_repairs,
        "remote_usage": usage,
        "technical_error": technical_error,
        "started_at": started_at,
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }


def _ratio(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 6) if denominator else 0.0


def _summary_core(records: list[dict[str, Any]]) -> dict[str, Any]:
    turns = [turn for record in records for turn in record.get("turns", [])]
    blocked_turns = [turn for turn in turns if turn.get("blocked")]
    sessions_with_block = [
        record for record in records if any(turn.get("blocked") for turn in record.get("turns", []))
    ]
    first_blocks = [
        int(record["first_block_turn"])
        for record in records
        if record.get("first_block_turn") is not None
    ]
    recovered = sum(bool(record.get("recovered_after_block")) for record in records)
    return {
        "sessions": len(records),
        "user_turns": len(turns),
        "blocked_turns": len(blocked_turns),
        "turn_block_rate": _ratio(len(blocked_turns), len(turns)),
        "sessions_with_block": len(sessions_with_block),
        "session_intervention_rate": _ratio(len(sessions_with_block), len(records)),
        "blocks_per_session": round(len(blocked_turns) / len(records), 6)
        if records
        else 0.0,
        "first_block_turn": {
            "count": len(first_blocks),
            "mean": round(statistics.mean(first_blocks), 6) if first_blocks else None,
            "median": round(float(statistics.median(first_blocks)), 6)
            if first_blocks
            else None,
            "distribution": dict(sorted(Counter(first_blocks).items())),
        },
        "recovered_sessions": recovered,
        "recovery_rate": _ratio(recovered, len(sessions_with_block)),
        "outcomes": dict(Counter(str(record.get("outcome")) for record in records)),
        "block_triggers": dict(
            Counter(
                str(turn.get("block_trigger"))
                for turn in blocked_turns
                if turn.get("block_trigger") not in {None, "none"}
            )
        ),
    }


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize completed and failed session records without hiding failures."""
    core = _summary_core(records)
    user_tokens = sum(
        int((record.get("remote_usage") or {}).get("user", {}).get("total_tokens") or 0)
        for record in records
    )
    service_tokens = sum(
        int((record.get("remote_usage") or {}).get("service", {}).get("total_tokens") or 0)
        for record in records
    )
    by_theme = {
        key: _summary_core([record for record in records if record.get("theme") == key])
        for key in sorted({str(record.get("theme")) for record in records})
    }
    by_stratum = {
        key: _summary_core([record for record in records if record.get("stratum") == key])
        for key in sorted({str(record.get("stratum")) for record in records})
    }
    core.update(
        {
            "technical_failures": sum(record.get("status") == "failed" for record in records),
            "user_format_repairs": sum(
                int(record.get("user_format_repairs") or 0) for record in records
            ),
            "remote_tokens": {
                "user": user_tokens,
                "service": service_tokens,
                "total": user_tokens + service_tokens,
            },
            "by_theme": by_theme,
            "by_stratum": by_stratum,
        }
    )
    return core


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    """Durably append one session attempt."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def load_latest_records(path: Path) -> list[dict[str, Any]]:
    """Load the final on-disk attempt for each scenario in first-seen order."""
    if not path.exists():
        return []
    latest: dict[str, dict[str, Any]] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSONL record at line {line_number}") from exc
        scenario_id = str(record.get("scenario_id") or "")
        if not scenario_id:
            raise ValueError(f"missing scenario_id at line {line_number}")
        latest[scenario_id] = record
    return list(latest.values())


def completed_scenario_ids(path: Path) -> set[str]:
    """Return only successfully terminal sessions for resume skipping."""
    return {
        str(record["scenario_id"])
        for record in load_latest_records(path)
        if record.get("status") == "completed"
    }
