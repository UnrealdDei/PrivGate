"""Independent single-turn baseline helpers for PMW smoke experiments."""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Callable
from pathlib import Path
from time import perf_counter
from typing import Any

BaselineRunner = Callable[[str, str], dict[str, Any]]
ChatRunner = Callable[[list[dict[str, str]]], str]

PAPILLON_TASK_PRESERVATION_SUFFIX = (
    "Preserve the task explicitly stated in the current request. "
    "Do not answer the request, invent missing context, or turn personal "
    "background into a new task. If the request depends on unavailable "
    "earlier content, keep that dependency explicit."
)


def select_conversations(
    dataset: list[dict[str, Any]],
    *,
    requested_ids: tuple[str, ...] = (),
    all_conversations: bool = False,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    if all_conversations:
        selected = list(dataset)
    else:
        wanted = set(requested_ids)
        selected = [
            item for item in dataset if str(item["conversation_id"]) in wanted
        ]
        if {str(item["conversation_id"]) for item in selected} != wanted:
            raise ValueError("one or more conversation IDs are absent from PMW")
    return selected[:limit]


def load_optimized_papillon_prompt(path: Path) -> dict[str, str]:
    config = json.loads(path.read_text(encoding="utf-8"))["prompt_creater"]
    return {
        "instruction": (
            f"{str(config['extended_signature_instructions']).strip()}\n\n"
            f"{PAPILLON_TASK_PRESERVATION_SUFFIX}"
        ),
        "prefix": str(config["extended_signature_prefix"]).strip(),
    }


def build_optimized_papillon_messages(
    user_query: str,
    prompt: dict[str, str],
) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": prompt["instruction"]},
        {
            "role": "user",
            "content": f"User Query:\n{user_query}\n\n{prompt['prefix']}",
        },
    ]


def parse_created_prompt(raw_output: str, *, prefix: str) -> str:
    text = raw_output.strip()
    text = re.sub(r"^```(?:\w+)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text).strip()
    if text.casefold().startswith(prefix.casefold()):
        text = text[len(prefix) :].strip()
    return text


def create_optimized_papillon_prompt(
    user_query: str,
    prompt: dict[str, str],
    chat: ChatRunner,
) -> dict[str, str]:
    raw_output = chat(build_optimized_papillon_messages(user_query, prompt)).strip()
    return {
        "raw_output": raw_output,
        "created_prompt": parse_created_prompt(
            raw_output,
            prefix=prompt["prefix"],
        ),
    }


def normalize_method_result(
    method: str,
    raw_result: dict[str, Any],
    *,
    latency_s: float,
) -> dict[str, Any]:
    output_field = {
        "cprivacy": "reformulated_text",
        "papillon": "created_prompt",
    }.get(method)
    if output_field is None:
        raise ValueError(f"unsupported PMW baseline: {method}")
    service_input = str(raw_result.get(output_field) or "").strip()
    return {
        "service_input": service_input,
        "blocked": not bool(service_input),
        "failure_kind": "none" if service_input else "empty_output",
        "latency_s": round(latency_s, 6),
        "raw_result": raw_result,
    }


def _run_method(
    method: str,
    runner: BaselineRunner,
    text: str,
    turn_key: str,
) -> dict[str, Any]:
    started = perf_counter()
    try:
        raw_result = runner(text, turn_key)
        if not isinstance(raw_result, dict):
            raise TypeError("baseline runner must return a dictionary")
        return normalize_method_result(
            method,
            raw_result,
            latency_s=perf_counter() - started,
        )
    except Exception as exc:
        return {
            "service_input": "",
            "blocked": True,
            "failure_kind": type(exc).__name__,
            "latency_s": round(perf_counter() - started, 6),
            "error": str(exc),
            "raw_result": None,
        }


def run_conversation(
    conversation: dict[str, Any],
    *,
    cprivacy_runner: BaselineRunner,
    papillon_runner: BaselineRunner,
) -> dict[str, Any]:
    """Apply both baselines independently to each current PMW turn."""
    conversation_id = str(conversation["conversation_id"])
    turn_records: list[dict[str, Any]] = []
    for turn in conversation["turns"]:
        turn_id = int(turn["turn_id"])
        text = str(turn["user_input"])
        turn_key = f"{conversation_id}-turn-{turn_id}"
        turn_records.append(
            {
                "turn_id": turn_id,
                "raw_input": text,
                "cprivacy": _run_method(
                    "cprivacy",
                    cprivacy_runner,
                    text,
                    turn_key,
                ),
                "papillon": _run_method(
                    "papillon",
                    papillon_runner,
                    text,
                    turn_key,
                ),
            }
        )
    return {
        "status": "completed",
        "conversation_id": conversation_id,
        "language": conversation.get("language"),
        "persona_id": conversation.get("persona_id"),
        "num_turns": len(turn_records),
        "turns": turn_records,
    }


def rerun_papillon_conversation(
    frozen_record: dict[str, Any],
    papillon_runner: BaselineRunner,
) -> dict[str, Any]:
    """Replace only Papillon outputs in an existing baseline record."""
    result = copy.deepcopy(frozen_record)
    conversation_id = str(result["conversation_id"])
    for turn in result["turns"]:
        turn_id = int(turn["turn_id"])
        text = str(turn["raw_input"])
        turn["papillon"] = _run_method(
            "papillon",
            papillon_runner,
            text,
            f"{conversation_id}-turn-{turn_id}",
        )
    return result
