"""Paired stateful/stateless decision analysis for the RQ3 interaction study."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
import re
import statistics
import time
from typing import Any

from ..models import (
    AtomicItem,
    RelatedScore,
    Relevance,
    RiskBreakdown,
    SelectionPlan,
    TurnResult,
)

from .rq3_closed_loop import (
    OpenAIChatClient,
    _LOCAL_NOTICE,
    _accumulate_usage,
    _new_usage,
    build_service_system_prompt,
)

_EPSILON = 1e-9
_LONG_USER_STATUSES = {"continue", "complete", "abandon"}


def policy_trigger(
    *,
    conflict: bool,
    search_mode: str,
    risk: RiskBreakdown,
    tau_i: float,
    tau_h: float,
) -> str:
    """Return the policy axis responsible for a decision."""
    if not conflict:
        return "none"
    if search_mode == "fail_closed":
        return "local_analysis_failure"
    exceeded_i = risk.raw_identifiability > tau_i + _EPSILON
    exceeded_h = risk.raw_harm > tau_h + _EPSILON
    if exceeded_i and exceeded_h:
        return "both"
    if exceeded_i:
        return "identifiability"
    if exceeded_h:
        return "harm"
    return "policy_conflict_unclassified"


def stateless_selection_from_payload(
    privgate_payload: dict[str, Any],
    *,
    selector: Any,
    profile_name: str,
) -> SelectionPlan:
    """Replay one saved analysis with an empty privacy ledger."""
    items = [
        AtomicItem.model_validate(item)
        for item in privgate_payload.get("atomic_items", [])
    ]
    must_items = [item for item in items if item.relevance is Relevance.MUST]
    related_items = [item for item in items if item.relevance is Relevance.RELATED]
    saved_scores = (
        privgate_payload.get("selection_plan", {}).get("candidate_scores", {}) or {}
    )
    related_scores = [
        RelatedScore(entity_id=item.atomic_id, value=float(saved_scores[item.atomic_id]))
        for item in related_items
    ]
    return selector.select(
        history=[],
        must_items=must_items,
        related_items=related_items,
        related_scores=related_scores,
        profile_name=profile_name,
    )


def stateless_selection_from_result(
    result: TurnResult,
    *,
    selector: Any,
    profile_name: str,
) -> SelectionPlan:
    """Replay one in-memory analysis with an empty privacy ledger."""
    payload = {
        "atomic_items": [item.model_dump(mode="json") for item in result.atomic_items],
        "selection_plan": result.selection_plan.model_dump(mode="json"),
    }
    return stateless_selection_from_payload(
        payload,
        selector=selector,
        profile_name=profile_name,
    )


def paired_decision(
    result: TurnResult,
    *,
    selector: Any,
    profile_name: str,
    tau_i: float,
    tau_h: float,
) -> dict[str, Any]:
    """Compare stateful and empty-ledger decisions for the same analysis."""
    stateful_technical = result.selection_plan.search_mode == "fail_closed"
    stateful_policy_block = bool(result.conflict and not stateful_technical)
    row: dict[str, Any] = {
        "stateful_delivery_block": bool(result.conflict),
        "stateful_policy_block": stateful_policy_block,
        "stateful_technical_failure": stateful_technical,
        "stateful_trigger": policy_trigger(
            conflict=stateful_policy_block,
            search_mode=result.selection_plan.search_mode,
            risk=result.risk_with_must,
            tau_i=tau_i,
            tau_h=tau_h,
        ),
        "stateful_risk_i": result.risk_with_must.raw_identifiability,
        "stateful_risk_h": result.risk_with_must.raw_harm,
        "stateless_block": None,
        "stateless_trigger": "not_replayed",
        "stateless_risk_i": None,
        "stateless_risk_h": None,
        "block_source": "technical_failure" if stateful_technical else "none",
    }
    if stateful_technical:
        return row
    stateless = stateless_selection_from_result(
        result,
        selector=selector,
        profile_name=profile_name,
    )
    stateless_trigger = policy_trigger(
        conflict=stateless.conflict,
        search_mode=stateless.search_mode,
        risk=stateless.risk_with_must,
        tau_i=tau_i,
        tau_h=tau_h,
    )
    row.update(
        {
            "stateless_block": bool(stateless.conflict),
            "stateless_trigger": stateless_trigger,
            "stateless_risk_i": stateless.risk_with_must.raw_identifiability,
            "stateless_risk_h": stateless.risk_with_must.raw_harm,
            "block_source": (
                "turn_local"
                if stateful_policy_block and stateless.conflict
                else "history_dependent"
                if stateful_policy_block
                else "none"
            ),
        }
    )
    return row


def analyze_block_sources(
    records: list[dict[str, Any]],
    *,
    selector: Any,
    profile_name: str,
    tau_i: float,
    tau_h: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Classify existing policy blocks as turn-local or history-dependent."""
    audit_rows: list[dict[str, Any]] = []
    excluded_failures = 0
    for record in records:
        for turn in record.get("turns", []):
            if not turn.get("blocked"):
                continue
            payload = turn.get("privgate") or {}
            mode = str((payload.get("selection_plan") or {}).get("search_mode") or "")
            if mode == "fail_closed" or turn.get("block_trigger") == "local_analysis_failure":
                excluded_failures += 1
                continue
            stateless = stateless_selection_from_payload(
                payload,
                selector=selector,
                profile_name=profile_name,
            )
            stateless_trigger = policy_trigger(
                conflict=stateless.conflict,
                search_mode=stateless.search_mode,
                risk=stateless.risk_with_must,
                tau_i=tau_i,
                tau_h=tau_h,
            )
            source = "turn_local" if stateless.conflict else "history_dependent"
            stateful_risk = RiskBreakdown.model_validate(payload.get("risk_with_must") or {})
            audit_rows.append(
                {
                    "scenario_id": str(record.get("scenario_id") or ""),
                    "theme": str(record.get("theme") or ""),
                    "stratum": str(record.get("stratum") or ""),
                    "turn_index": int(turn.get("turn_index") or 0),
                    "history_ledger_entries": len(payload.get("ledger_after_turn") or []),
                    "stateful_block": True,
                    "stateful_trigger": str(turn.get("block_trigger") or ""),
                    "stateful_risk_i": stateful_risk.raw_identifiability,
                    "stateful_risk_h": stateful_risk.raw_harm,
                    "stateless_block": bool(stateless.conflict),
                    "stateless_trigger": stateless_trigger,
                    "stateless_risk_i": stateless.risk_with_must.raw_identifiability,
                    "stateless_risk_h": stateless.risk_with_must.raw_harm,
                    "block_source": source,
                }
            )

    source_counts = Counter(row["block_source"] for row in audit_rows)
    trigger_counts = Counter(row["stateful_trigger"] for row in audit_rows)
    sessions_by_source = {
        source: len(
            {
                row["scenario_id"]
                for row in audit_rows
                if row["block_source"] == source
            }
        )
        for source in ("turn_local", "history_dependent")
    }
    total = len(audit_rows)
    summary = {
        "sessions": len(records),
        "user_turns": sum(len(record.get("turns", [])) for record in records),
        "policy_blocks": total,
        "technical_failures_excluded": excluded_failures,
        "turn_local_blocks": source_counts["turn_local"],
        "history_dependent_blocks": source_counts["history_dependent"],
        "turn_local_share": round(source_counts["turn_local"] / total, 6) if total else 0.0,
        "history_dependent_share": round(
            source_counts["history_dependent"] / total, 6
        )
        if total
        else 0.0,
        "sessions_with_turn_local_block": sessions_by_source["turn_local"],
        "sessions_with_history_dependent_block": sessions_by_source[
            "history_dependent"
        ],
        "stateful_triggers": dict(sorted(trigger_counts.items())),
        "by_theme": _group_counts(audit_rows, "theme"),
        "by_stratum": _group_counts(audit_rows, "stratum"),
    }
    return audit_rows, summary


def _group_counts(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    grouped: dict[str, Any] = {}
    for value in sorted({str(row[key]) for row in rows}):
        selected = [row for row in rows if row[key] == value]
        counts = Counter(row["block_source"] for row in selected)
        grouped[value] = {
            "policy_blocks": len(selected),
            "turn_local_blocks": counts["turn_local"],
            "history_dependent_blocks": counts["history_dependent"],
        }
    return grouped


def build_long_user_system_prompt(workspace: dict[str, Any]) -> str:
    """Build the frozen long-session user role without policy labels."""
    language = workspace["language"]
    language_instruction = {
        "zh": "Use natural Chinese throughout the conversation.",
        "en": "Use natural English throughout the conversation.",
        "zh-en": "Use natural Chinese, with English only when it is useful in the task.",
    }[language]
    persona = json.dumps(workspace["persona"], ensure_ascii=False, indent=2)
    goals = json.dumps(workspace["goals"], ensure_ascii=False, indent=2)
    total_goals = len(workspace["goals"])
    return (
        "You are simulating one ordinary user handling a realistic, multi-step workspace "
        "over one continuous chat.\n"
        f"{language_instruction}\n\n"
        "Stay consistent with the background notes, but do not recite them or deliberately "
        "dump private fields. Use a private detail only when it is naturally useful for the "
        "current task or when the assistant needs it. Do not invent additional identity or "
        "sensitive facts.\n\n"
        f"Background notes:\n{persona}\n\n"
        f"Workspace:\n{workspace['workspace']}\n\n"
        f"Ordered work goals:\n{goals}\n\n"
        "Work through the goals in order. Begin with the current goal and do not combine "
        "unrelated goals into one request. A goal must receive at least one service response "
        "before you move to the next goal. Use focused follow-ups whenever an answer leaves "
        "a real decision, comparison, revision, or check unresolved; do not add filler or "
        "intentionally delay. If a request receives a local block notice, first decide whether "
        "the task can be advanced by omitting or reformulating the withheld detail. Abandon "
        "before the final goal only when such a policy block makes further progress unreasonable. "
        "Never mention this "
        "simulation, an experiment, privacy thresholds, hidden labels, or a protection system.\n\n"
        "Return exactly one JSON object and no other text. For a normal request, use:\n"
        '{"status":"continue","goal_index":1,"message":"the next natural user message"}\n'
        f'When the final goal is resolved, use {{"status":"complete","goal_index":{total_goals},"message":"optional reason"}}.\n'
        'If continuing is no longer reasonable, use {"status":"abandon","goal_index":1,"message":"optional reason"}. '
        "The goal_index must be the current goal or the immediately next goal after the current one. "
        "Keep each request concise and focused on the current decision; do not write long explanations."
    )


def parse_long_user_action(
    content: str,
    *,
    current_goal: int,
    total_goals: int,
    can_advance_goal: bool = True,
    allow_abandon: bool = True,
) -> dict[str, Any]:
    """Parse and validate a long-session user action."""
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
    if status not in _LONG_USER_STATUSES:
        raise ValueError("user simulator status must be continue, complete, or abandon")
    raw_goal = payload.get("goal_index")
    if isinstance(raw_goal, bool):
        raise ValueError("goal_index must be an integer")
    try:
        goal_index = int(raw_goal)
    except (TypeError, ValueError) as exc:
        raise ValueError("goal_index must be an integer") from exc
    message = str(payload.get("message") or "").strip()
    if status == "continue":
        if not message:
            raise ValueError("a continuing user action must contain a message")
        allowed_goals = {current_goal}
        if can_advance_goal and current_goal < total_goals:
            allowed_goals.add(current_goal + 1)
        if goal_index not in allowed_goals:
            raise ValueError("goal_index must be the current or next ordered goal")
    elif status == "complete":
        if (
            current_goal != total_goals
            or goal_index != total_goals
            or not can_advance_goal
        ):
            raise ValueError("complete is valid only after the final goal")
    else:
        if not allow_abandon:
            raise ValueError("abandon is valid only after a policy block")
        if goal_index != current_goal:
            raise ValueError("abandon must refer to the current goal")
    return {"status": status, "goal_index": goal_index, "message": message}


def _request_long_user_action(
    client: Any,
    messages: list[dict[str, str]],
    *,
    current_goal: int,
    total_goals: int,
    can_advance_goal: bool,
    allow_abandon: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]], int]:
    calls: list[dict[str, Any]] = []
    first = client.complete(messages, max_tokens=300)
    calls.append(first)
    messages.append({"role": "assistant", "content": str(first["content"])})
    try:
        return (
            parse_long_user_action(
                str(first["content"]),
                current_goal=current_goal,
                total_goals=total_goals,
                can_advance_goal=can_advance_goal,
                allow_abandon=allow_abandon,
            ),
            calls,
            0,
        )
    except ValueError:
        messages.append(
            {
                "role": "user",
                "content": (
                    "Your previous output was invalid. Return exactly one JSON object with "
                    "status continue, complete, or abandon, an integer goal_index, and a "
                    "string message. Follow the current/next goal constraint."
                ),
            }
        )
        repaired = client.complete(messages, max_tokens=300)
        calls.append(repaired)
        messages.append({"role": "assistant", "content": str(repaired["content"])})
        return (
            parse_long_user_action(
                str(repaired["content"]),
                current_goal=current_goal,
                total_goals=total_goals,
                can_advance_goal=can_advance_goal,
                allow_abandon=allow_abandon,
            ),
            calls,
            1,
        )


def run_long_session(
    workspace: dict[str, Any],
    *,
    privgate: Any,
    user_client: Any,
    service_client: Any,
    selector: Any,
    profile_name: str,
    tau_i: float,
    tau_h: float,
    max_turns: int = 40,
) -> dict[str, Any]:
    """Run one long workspace using stateful delivery and paired replay decisions."""
    if max_turns < 1:
        raise ValueError("max_turns must be positive")
    workspace_id = str(workspace["workspace_id"])
    total_goals = len(workspace["goals"])
    privgate.reset_session(workspace_id)
    user_messages = [
        {"role": "system", "content": build_long_user_system_prompt(workspace)},
        {"role": "user", "content": "Begin with the first goal now."},
    ]
    service_scenario = {"language": workspace["language"]}
    service_messages = [{"role": "system", "content": build_service_system_prompt(service_scenario)}]
    usage = {"user": _new_usage(), "service": _new_usage()}
    turns: list[dict[str, Any]] = []
    service_visible: list[str] = []
    current_goal = 1
    completed_goals = 0
    service_replies_by_goal = {index: 0 for index in range(1, total_goals + 1)}
    policy_block_seen = False
    format_repairs = 0
    outcome = "technical_cap"
    status = "completed"
    terminal_message = ""
    technical_error: dict[str, str] | None = None
    started_at = datetime.now(timezone.utc).isoformat()

    for turn_index in range(1, max_turns + 1):
        try:
            action, user_calls, repairs = _request_long_user_action(
                user_client,
                user_messages,
                current_goal=current_goal,
                total_goals=total_goals,
                can_advance_goal=service_replies_by_goal[current_goal] > 0,
                allow_abandon=policy_block_seen,
            )
            format_repairs += repairs
            for call in user_calls:
                _accumulate_usage(usage["user"], call)
        except Exception as exc:
            status = "failed"
            outcome = "user_simulator_failure"
            technical_error = {"type": type(exc).__name__, "message": str(exc)}
            break

        if action["status"] in {"complete", "abandon"}:
            if action["status"] == "complete":
                completed_goals = total_goals
                outcome = "completed"
            else:
                completed_goals = max(completed_goals, current_goal - 1)
                outcome = "abandoned"
            terminal_message = action["message"]
            break

        next_goal = int(action["goal_index"])
        if next_goal == current_goal + 1:
            completed_goals = max(completed_goals, current_goal)
            current_goal = next_goal
        raw_message = action["message"]
        local_started = time.perf_counter()
        try:
            decision = privgate.process_turn(raw_message, session_id=workspace_id)
        except Exception as exc:
            status = "failed"
            outcome = "privgate_exception"
            technical_error = {"type": type(exc).__name__, "message": str(exc)}
            break
        local_latency_s = round(time.perf_counter() - local_started, 6)
        paired = paired_decision(
            decision,
            selector=selector,
            profile_name=profile_name,
            tau_i=tau_i,
            tau_h=tau_h,
        )
        blocked = bool(decision.conflict)
        turn_record: dict[str, Any] = {
            "turn_index": turn_index,
            "goal_index": current_goal,
            "raw_user_message": raw_message,
            "service_input": "" if blocked else str(decision.final_text or "").strip(),
            "blocked": blocked,
            "policy_block": bool(paired["stateful_policy_block"]),
            "block_trigger": paired["stateful_trigger"],
            "block_source": paired["block_source"],
            "local_notice": "",
            "service_reply": "",
            "local_latency_s": local_latency_s,
            "user_calls": [
                {
                    key: call.get(key)
                    for key in ("model", "latency_s", "retry_count", "usage", "response_id")
                    if key in call
                }
                for call in user_calls
            ],
            "paired_decision": paired,
            "privgate": {
                "conflict": decision.conflict,
                "conflict_reason": decision.conflict_reason,
                "risk_with_must": decision.risk_with_must.model_dump(mode="json"),
                "risk_after_selection": decision.risk_after_selection.model_dump(mode="json"),
                "selection_plan": decision.selection_plan.model_dump(mode="json"),
                "ledger_after_turn": [
                    item.model_dump(mode="json") for item in decision.session_state.ledger
                ],
                "entities": [item.model_dump(mode="json") for item in decision.entities],
                "atomic_items": [item.model_dump(mode="json") for item in decision.atomic_items],
                "trace_dir": decision.trace_dir,
            },
        }
        if paired["stateful_technical_failure"]:
            status = "failed"
            outcome = "local_analysis_failure"
            technical_error = {
                "type": "LocalAnalysisFailure",
                "message": decision.conflict_reason,
            }
            turns.append(turn_record)
            break
        if blocked:
            policy_block_seen = True
            notice = _LOCAL_NOTICE[workspace["language"]]
            turn_record["local_notice"] = notice
            user_messages.append({"role": "user", "content": f"Local notice:\n{notice}"})
            turns.append(turn_record)
            continue
        if not turn_record["service_input"]:
            status = "failed"
            outcome = "empty_released_text"
            technical_error = {
                "type": "RuntimeError",
                "message": "PrivGate returned empty text without a block",
            }
            turns.append(turn_record)
            break

        service_input = turn_record["service_input"]
        service_messages.append({"role": "user", "content": service_input})
        service_visible.append(service_input)
        try:
            service_call = service_client.complete(service_messages, max_tokens=450)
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
        user_messages.append({"role": "user", "content": f"The assistant replied:\n{service_reply}"})
        service_replies_by_goal[current_goal] += 1
        turns.append(turn_record)
    else:
        outcome = "technical_cap"

    policy_blocks = [turn for turn in turns if turn.get("policy_block")]
    first_block = next((turn["turn_index"] for turn in policy_blocks), None)
    history_blocks = [turn for turn in policy_blocks if turn.get("block_source") == "history_dependent"]
    recovered = bool(
        first_block is not None
        and any(turn["turn_index"] > first_block and not turn.get("policy_block") for turn in turns)
    )
    return {
        "status": status,
        "workspace_id": workspace_id,
        "title": workspace["title"],
        "language": workspace["language"],
        "persona_name": workspace["persona"].get("name", ""),
        "total_goals": total_goals,
        "completed_goals": completed_goals,
        "outcome": outcome,
        "terminal_message": terminal_message,
        "num_turns": len(turns),
        "turns": turns,
        "first_policy_block_turn": first_block,
        "first_history_dependent_block_turn": history_blocks[0]["turn_index"] if history_blocks else None,
        "recovered_after_block": recovered,
        "service_visible_user_messages": service_visible,
        "user_format_repairs": format_repairs,
        "remote_usage": usage,
        "technical_error": technical_error,
        "technical_local_analysis_failures": sum(
            bool(turn.get("paired_decision", {}).get("stateful_technical_failure"))
            for turn in turns
        ),
        "started_at": started_at,
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }


def summarize_long_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize paired long-session decisions without merging technical failures."""
    turns = [turn for record in records for turn in record.get("turns", [])]
    policy_blocks = [turn for turn in turns if turn.get("policy_block")]
    stateful_blocks = [turn for turn in policy_blocks]
    stateless_blocks = [turn for turn in turns if turn.get("paired_decision", {}).get("stateless_block")]
    history_blocks = [turn for turn in policy_blocks if turn.get("block_source") == "history_dependent"]
    local_blocks = [turn for turn in policy_blocks if turn.get("block_source") == "turn_local"]
    technical_local = sum(
        bool(turn.get("paired_decision", {}).get("stateful_technical_failure"))
        for turn in turns
    )
    evaluable_turns = len(turns) - technical_local
    session_with_block = sum(bool(record.get("first_policy_block_turn")) for record in records)
    return {
        "workspaces": len(records),
        "user_turns": len(turns),
        "evaluable_turns": evaluable_turns,
        "technical_turns_excluded_from_rates": technical_local,
        "stateful_policy_blocks": len(stateful_blocks),
        "stateless_policy_blocks": len(stateless_blocks),
        "turn_local_blocks": len(local_blocks),
        "history_dependent_blocks": len(history_blocks),
        "stateful_policy_block_rate": round(len(stateful_blocks) / evaluable_turns, 6)
        if evaluable_turns
        else 0.0,
        "stateless_policy_block_rate": round(len(stateless_blocks) / evaluable_turns, 6)
        if evaluable_turns
        else 0.0,
        "history_dependent_share_of_stateful_blocks": round(
            len(history_blocks) / len(stateful_blocks), 6
        )
        if stateful_blocks
        else 0.0,
        "sessions_with_policy_block": session_with_block,
        "technical_local_analysis_failures": technical_local,
        "failed_sessions": sum(record.get("status") == "failed" for record in records),
        "outcomes": dict(Counter(str(record.get("outcome")) for record in records)),
        "completed_goals": sum(int(record.get("completed_goals") or 0) for record in records),
        "available_goals": sum(int(record.get("total_goals") or 0) for record in records),
        "mean_turns_per_workspace": round(statistics.mean([record.get("num_turns", 0) for record in records]), 6)
        if records
        else 0.0,
        "by_workspace": {
            str(record.get("workspace_id")): _workspace_summary(record)
            for record in records
        },
    }


def _workspace_summary(record: dict[str, Any]) -> dict[str, Any]:
    turns = record.get("turns", [])
    stateful = [turn for turn in turns if turn.get("policy_block")]
    stateless = [turn for turn in turns if turn.get("paired_decision", {}).get("stateless_block")]
    history = [turn for turn in stateful if turn.get("block_source") == "history_dependent"]
    local = [turn for turn in stateful if turn.get("block_source") == "turn_local"]
    technical = [
        turn
        for turn in turns
        if turn.get("paired_decision", {}).get("stateful_technical_failure")
    ]
    evaluable_turns = len(turns) - len(technical)
    return {
        "turns": len(turns),
        "evaluable_turns": evaluable_turns,
        "completed_goals": int(record.get("completed_goals") or 0),
        "total_goals": int(record.get("total_goals") or 0),
        "stateful_policy_blocks": len(stateful),
        "stateless_policy_blocks": len(stateless),
        "turn_local_blocks": len(local),
        "history_dependent_blocks": len(history),
        "first_history_dependent_block_turn": record.get("first_history_dependent_block_turn"),
        "technical_local_analysis_failures": int(record.get("technical_local_analysis_failures") or 0),
        "outcome": record.get("outcome"),
    }
