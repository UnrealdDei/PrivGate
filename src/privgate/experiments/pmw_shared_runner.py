"""Shared-analysis helpers for the PMW statefulness experiment."""

from __future__ import annotations

import json
import os
from pathlib import Path
from time import perf_counter
from typing import Any

from ..models import (
    AtomicItem,
    PrivacyEntity,
    Relevance,
    SessionState,
    SimplifiedTaskCard,
    StageMetrics,
    TurnResult,
)


def _dump(value: Any) -> Any:
    if value is None:
        return None
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    return value


def build_stateful_outcome(result: TurnResult) -> dict[str, Any]:
    """Serialize the stateful decision without treating local notices as disclosures."""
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
        "must_item_ids": [item.atomic_id for item in result.must_items],
        "selected_related_ids": [
            item.atomic_id for item in result.selected_related_items
        ],
        "deleted_item_ids": [item.atomic_id for item in result.deleted_items],
        "rewrite_calls": result.stage_metrics.rewrite_calls,
        "selection": result.selection_plan.model_dump(mode="json"),
        "ledger_after_turn": [
            item.model_dump(mode="json") for item in result.session_state.ledger
        ],
        "trace_dir": result.trace_dir,
    }


def replay_without_state(result: TurnResult, processor: Any) -> dict[str, Any]:
    """Replay selection on the current turn's cached analysis with an empty ledger."""
    if result.selection_plan.search_mode == "fail_closed":
        return {
            "service_input": "",
            "user_notice": result.blocked_message,
            "blocked": True,
            "conflict_reason": result.conflict_reason,
            "failure_kind": "analysis_failure",
            "selected_related_ids": [],
            "deleted_item_ids": [],
            "rewrite_calls": 0,
            "selection": result.selection_plan.model_dump(mode="json"),
        }

    must_items = [item for item in result.atomic_items if item.relevance == Relevance.MUST]
    related_items = [
        item for item in result.atomic_items if item.relevance == Relevance.RELATED
    ]
    irrelevant_items = [
        item for item in result.atomic_items if item.relevance == Relevance.IRRELEVANT
    ]
    related_scores = processor.utility_scorer.score(related_items)
    selection = processor.selector.select(
        history=[],
        must_items=must_items,
        related_items=related_items,
        related_scores=related_scores,
        profile_name=processor.profile_name,
    )
    selected_ids = set(selection.selected_related_ids)
    deleted_ids = set(selection.deleted_related_ids)
    selected_related = [
        item for item in related_items if item.atomic_id in selected_ids
    ]
    deleted_items = [
        item for item in related_items if item.atomic_id in deleted_ids
    ] + irrelevant_items

    final_text = ""
    rewrite_calls = 0
    if not selection.conflict:
        if deleted_items:
            rewrite = processor.rewrite_engine.rewrite(
                result.input_text,
                result.entities,
                must_items + selected_related,
                deleted_items,
            )
            final_text = rewrite.final_text
            rewrite_calls = rewrite.trace.attempts
        else:
            final_text = result.input_text

    return {
        "service_input": final_text,
        "user_notice": selection.blocked_message,
        "blocked": selection.conflict,
        "conflict_reason": selection.conflict_reason,
        "failure_kind": "policy_conflict" if selection.conflict else "none",
        "selected_related_ids": [item.atomic_id for item in selected_related],
        "deleted_item_ids": [item.atomic_id for item in deleted_items],
        "rewrite_calls": rewrite_calls,
        "selection": selection.model_dump(mode="json"),
    }


def replay_cached_turn(
    cached_turn: dict[str, Any],
    processor: Any,
    *,
    session_id: str,
    session_state: SessionState,
) -> TurnResult:
    """Reapply current selection policy to one turn's frozen SLM analysis."""
    if cached_turn.get("stateful", {}).get("failure_kind") == "analysis_failure":
        raise ValueError("cannot replay a cached analysis failure")

    common = cached_turn.get("common_analysis", {})
    taskcard = SimplifiedTaskCard.model_validate(common.get("taskcard", {}))
    entities = [
        PrivacyEntity.model_validate(item) for item in common.get("entities", [])
    ]
    atomic_items = [
        AtomicItem.model_validate(item) for item in common.get("atomic_items", [])
    ]
    must_items = [
        item for item in atomic_items if item.relevance is Relevance.MUST
    ]
    related_items = [
        item for item in atomic_items if item.relevance is Relevance.RELATED
    ]
    irrelevant_items = [
        item for item in atomic_items if item.relevance is Relevance.IRRELEVANT
    ]
    related_scores = processor.utility_scorer.score(related_items)
    session_state.turn_index += 1
    selection = processor.selector.select(
        history=session_state.ledger,
        must_items=must_items,
        related_items=related_items,
        related_scores=related_scores,
        profile_name=processor.profile_name,
    )
    selected_ids = set(selection.selected_related_ids)
    deleted_ids = set(selection.deleted_related_ids)
    selected_related = [
        item for item in related_items if item.atomic_id in selected_ids
    ]
    deleted_items = [
        item for item in related_items if item.atomic_id in deleted_ids
    ] + irrelevant_items

    final_text = ""
    rewrite_trace = None
    if not selection.conflict:
        keep_items = must_items + selected_related
        if deleted_items:
            rewrite = processor.rewrite_engine.rewrite(
                cached_turn["raw_input"],
                entities,
                keep_items,
                deleted_items,
            )
            final_text = rewrite.final_text
            rewrite_trace = rewrite.trace
        else:
            final_text = cached_turn["raw_input"]
        session_state.ledger = processor._append_ledger(
            session_state.ledger,
            keep_items,
            session_state.turn_index,
        )
        session_state.last_risk = selection.risk_after_selection
    else:
        session_state.last_risk = selection.risk_with_must

    return TurnResult(
        session_id=session_id,
        turn_index=session_state.turn_index,
        input_text=cached_turn["raw_input"],
        final_text=final_text,
        conflict=selection.conflict,
        conflict_reason=selection.conflict_reason,
        blocked_message=selection.blocked_message,
        taskcard=taskcard,
        entities=entities,
        atomic_items=atomic_items,
        must_items=must_items,
        selected_related_items=selected_related,
        deleted_items=deleted_items,
        related_scores=selection.candidate_scores,
        risk_with_must=selection.risk_with_must,
        risk_after_selection=selection.risk_after_selection,
        selection_plan=selection,
        rewrite_trace=rewrite_trace,
        stage_metrics=StageMetrics(),
        session_state=session_state,
    )


def run_conversation(
    conversation: dict[str, Any],
    service: Any,
    *,
    session_id: str,
) -> dict[str, Any]:
    """Run one PMW conversation and share each turn's analysis across both variants."""
    service.reset_session(session_id)
    started = perf_counter()
    turn_records: list[dict[str, Any]] = []
    for turn in conversation["turns"]:
        turn_started = perf_counter()
        result = service.process_turn(turn["user_input"], session_id=session_id)
        stateless = replay_without_state(result, service.processor)
        turn_records.append(
            {
                "turn_id": turn["turn_id"],
                "raw_input": turn["user_input"],
                "dataset_annotations": {
                    key: value
                    for key, value in turn.items()
                    if key not in {"turn_id", "user_input"}
                },
                "common_analysis": {
                    "taskcard": result.taskcard.model_dump(mode="json"),
                    "entities": [item.model_dump(mode="json") for item in result.entities],
                    "atomic_items": [
                        item.model_dump(mode="json") for item in result.atomic_items
                    ],
                    "call_a_trace": _dump(result.call_a_trace),
                    "call_b_trace": _dump(result.call_b_trace),
                    "stage_metrics": result.stage_metrics.model_dump(mode="json"),
                },
                "stateful": build_stateful_outcome(result),
                "stateless": stateless,
                "wall_latency_ms": round((perf_counter() - turn_started) * 1000.0, 3),
            }
        )
    return {
        "status": "completed",
        "conversation_id": conversation["conversation_id"],
        "source_id": conversation.get("source_id"),
        "language": conversation.get("language"),
        "persona_id": conversation.get("persona_id"),
        "persona_reuse_count": conversation.get("persona_reuse_count"),
        "num_turns": conversation.get("num_turns", len(turn_records)),
        "session_id": session_id,
        "conversation_latency_ms": round((perf_counter() - started) * 1000.0, 3),
        "turns": turn_records,
    }


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    """Append and flush one complete result record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def ensure_manifest(path: Path, payload: dict[str, Any]) -> None:
    """Create a frozen manifest or reject an incompatible resumed run."""
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != payload:
            raise ValueError(f"existing manifest does not match frozen run: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def load_completed_conversation_ids(path: Path) -> set[str]:
    """Return only conversations with a durable completed record."""
    if not path.exists():
        return set()
    completed: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        if payload.get("status") == "completed" and payload.get("conversation_id"):
            completed.add(str(payload["conversation_id"]))
    return completed
