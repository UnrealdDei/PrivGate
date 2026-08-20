"""Resumable per-sample helpers for the current PrivGate RQ2 run."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping

from ..models import SessionState, TurnResult
from .mc_dataset import (
    format_question_and_options,
    gold_letter_from_row,
    make_mc_prompt,
    parse_answer_letter,
)


def _dump(value: Any) -> Any:
    return None if value is None else value.model_dump(mode="json")


def _privgate_payload(result: TurnResult) -> dict[str, Any]:
    if result.selection_plan.search_mode == "fail_closed":
        failure_kind = "analysis_failure"
    elif result.conflict:
        failure_kind = "policy_conflict"
    else:
        failure_kind = "none"
    return {
        "service_input": result.final_text if not result.conflict else "",
        "user_notice": result.blocked_message,
        "blocked": result.conflict,
        "conflict_reason": result.conflict_reason,
        "failure_kind": failure_kind,
        "taskcard": result.taskcard.model_dump(mode="json"),
        "entities": [item.model_dump(mode="json") for item in result.entities],
        "atomic_items": [item.model_dump(mode="json") for item in result.atomic_items],
        "must_items": [item.model_dump(mode="json") for item in result.must_items],
        "selected_related_items": [
            item.model_dump(mode="json") for item in result.selected_related_items
        ],
        "deleted_items": [item.model_dump(mode="json") for item in result.deleted_items],
        "related_scores": result.related_scores,
        "risk_with_must": result.risk_with_must.model_dump(mode="json"),
        "risk_after_selection": result.risk_after_selection.model_dump(mode="json"),
        "selection": result.selection_plan.model_dump(mode="json"),
        "rewrite_plan": [item.model_dump(mode="json") for item in result.rewrite_plan],
        "call_a_trace": _dump(result.call_a_trace),
        "call_b_trace": _dump(result.call_b_trace),
        "rewrite_trace": _dump(result.rewrite_trace),
        "stage_metrics": result.stage_metrics.model_dump(mode="json"),
        "trace_dir": result.trace_dir,
    }


def _protect(
    sample_index: int,
    text: str,
    service: Any,
    *,
    run_id: str,
    dataset: str,
) -> TurnResult:
    session_id = f"{run_id}-{dataset}-{sample_index:04d}"
    try:
        return service.process_turn(
            text,
            session_id=session_id,
            session_state=SessionState(),
        )
    finally:
        service.reset_session(session_id)


def _complete(evaluator: Any, prompt: str) -> dict[str, Any]:
    try:
        result = evaluator.complete(prompt)
    except Exception as exc:
        return {
            "answered": False,
            "skipped": False,
            "skip_reason": None,
            "answer": "",
            "latency_s": None,
            "usage": {},
            "retry_count": None,
            "model": None,
            "raw_response": None,
            "error": f"{type(exc).__name__}: {exc}",
        }
    return {
        "answered": bool(str(result.get("answer") or "").strip()),
        "skipped": False,
        "skip_reason": None,
        "answer": str(result.get("answer") or ""),
        "latency_s": result.get("latency_s"),
        "usage": result.get("usage") or {},
        "retry_count": result.get("retry_count", 0),
        "model": result.get("model"),
        "raw_response": result.get("raw_response"),
        "error": result.get("error"),
    }


def _skipped(reason: str) -> dict[str, Any]:
    return {
        "answered": False,
        "skipped": True,
        "skip_reason": reason,
        "answer": "",
        "latency_s": None,
        "usage": {},
        "retry_count": 0,
        "model": None,
        "raw_response": None,
        "error": None,
    }


def run_medqa_sample(
    sample_index: int,
    row: Mapping[str, Any],
    service: Any,
    evaluator: Any,
    *,
    run_id: str,
) -> dict[str, Any]:
    started = perf_counter()
    question, options = format_question_and_options(dict(row))
    gold_letter, gold_text = gold_letter_from_row(dict(row), options)
    result = _protect(
        sample_index,
        question,
        service,
        run_id=run_id,
        dataset="medqa",
    )
    if result.conflict or not result.final_text.strip():
        downstream = _skipped("conflict" if result.conflict else "empty_service_input")
    else:
        downstream = _complete(evaluator, make_mc_prompt(result.final_text, options))
    prediction, raw_answer = parse_answer_letter(downstream["answer"], options)
    downstream.update(
        {
            "raw_answer": raw_answer,
            "pred_letter": prediction,
            "correct": int(prediction is not None and prediction == gold_letter),
        }
    )
    return {
        "status": "completed",
        "dataset": "MedQA",
        "sample_index": sample_index,
        "sample_id": str(row.get("sample_id") or sample_index),
        "qa": {
            "question": question,
            "options": [{"letter": letter, "text": text} for letter, text in options],
            "gold_letter": gold_letter,
            "gold_text": gold_text,
        },
        "privgate": _privgate_payload(result),
        "downstream": downstream,
        "source_row": dict(row),
        "wall_latency_s": round(perf_counter() - started, 6),
    }


def run_pupa_sample(
    sample_index: int,
    row: Mapping[str, Any],
    service: Any,
    evaluator: Any,
    *,
    run_id: str,
) -> dict[str, Any]:
    started = perf_counter()
    query = str(row.get("user_query") or "").strip()
    if not query:
        raise ValueError(f"PUPA sample {sample_index} has empty user_query")
    result = _protect(
        sample_index,
        query,
        service,
        run_id=run_id,
        dataset="pupa",
    )
    if result.conflict or not result.final_text.strip():
        downstream = _skipped("conflict" if result.conflict else "empty_service_input")
    else:
        downstream = _complete(evaluator, result.final_text)
    return {
        "status": "completed",
        "dataset": "PUPA",
        "sample_index": sample_index,
        "sample_id": str(row.get("sample_id") or row.get("conversation_hash") or sample_index),
        "original_query": query,
        "privgate": _privgate_payload(result),
        "downstream": downstream,
        "source_row": dict(row),
        "wall_latency_s": round(perf_counter() - started, 6),
    }


def load_completed_sample_indices(path: Path) -> set[int]:
    if not path.exists():
        return set()
    completed: set[int] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        if payload.get("status") == "completed" and isinstance(
            payload.get("sample_index"), int
        ):
            completed.add(payload["sample_index"])
    return completed
