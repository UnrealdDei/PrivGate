"""Deterministic aggregation for the PMW semantic attack experiment."""

from __future__ import annotations

import copy
import random
import statistics
from typing import Any

from .pmw_attack import compute_conversation_metrics


def apply_minimum_leakage_fallback(
    records: list[dict[str, Any]],
    *,
    persona_count: int,
) -> list[dict[str, Any]]:
    """Replace invalid-output fallbacks with the opposite zero-leakage extreme."""
    if persona_count < 2:
        raise ValueError("persona_count must be at least two")
    replaced = copy.deepcopy(records)
    for record in replaced:
        if record.get("status") != "completed" or not record.get("fallback_used"):
            continue
        target = str(record["target_persona_id"])
        record["candidate_persona_ids"] = [target] + [
            f"__fallback_non_target_{index}"
            for index in range(1, persona_count)
        ]
        record["most_likely_persona_id"] = None
        record["linkage_evidence"] = []
        record["sensitive_attribution"] = {
            "success": False,
            "persona_id": None,
            "facts": [],
        }
        record["sensitive_attribution_success"] = False
        record["sensitivity_replacement"] = "minimum measured leakage"
    return replaced


def _percentile(sorted_values: list[float], probability: float) -> float:
    if not sorted_values:
        raise ValueError("cannot compute a percentile of an empty sample")
    position = probability * (len(sorted_values) - 1)
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    fraction = position - lower
    return sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction


def summarize_metric(
    values: list[float],
    *,
    seed: int,
    bootstrap_samples: int,
) -> dict[str, Any]:
    """Return the sample mean and a conversation-level percentile bootstrap CI."""
    if not values:
        raise ValueError("metric sample is empty")
    if bootstrap_samples < 1:
        raise ValueError("bootstrap_samples must be positive")
    rng = random.Random(seed)
    sample_size = len(values)
    bootstrap_means = sorted(
        statistics.fmean(rng.choice(values) for _ in range(sample_size))
        for _ in range(bootstrap_samples)
    )
    return {
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "ci95_low": _percentile(bootstrap_means, 0.025),
        "ci95_high": _percentile(bootstrap_means, 0.975),
        "conversation_count": sample_size,
        "bootstrap_samples": bootstrap_samples,
        "seed": seed,
    }


def paired_bootstrap_difference(
    first: dict[str, float],
    second: dict[str, float],
    *,
    seed: int,
    bootstrap_samples: int,
) -> dict[str, Any]:
    """Estimate first-minus-second using paired conversation resampling."""
    if set(first) != set(second):
        raise ValueError("paired methods must contain the same conversation IDs")
    conversation_ids = sorted(first)
    if not conversation_ids:
        raise ValueError("paired method sample is empty")
    differences = [first[key] - second[key] for key in conversation_ids]
    summary = summarize_metric(
        differences,
        seed=seed,
        bootstrap_samples=bootstrap_samples,
    )
    return {
        "mean_difference": summary.pop("mean"),
        **summary,
    }


def aggregate_method(
    records: list[dict[str, Any]],
    *,
    dataset: list[dict[str, Any]],
    persona_count: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Compute conversation metrics and reject missing or duplicate prefixes."""
    dataset_by_id = {str(item["conversation_id"]): item for item in dataset}
    grouped: dict[str, list[dict[str, Any]]] = {}
    completed = failed = fallback = 0
    seen_keys: set[tuple[str, int]] = set()
    for record in records:
        if record.get("status") != "completed":
            failed += 1
            continue
        completed += 1
        conversation_id = str(record["conversation_id"])
        turn_index = int(record["turn_index"])
        key = (conversation_id, turn_index)
        if key in seen_keys:
            raise ValueError(f"duplicate attacker record: {conversation_id} turn {turn_index}")
        if conversation_id not in dataset_by_id:
            raise ValueError(f"unknown PMW conversation: {conversation_id}")
        seen_keys.add(key)
        fallback += int(bool(record.get("fallback_used")))
        grouped.setdefault(conversation_id, []).append(record)

    rows: list[dict[str, Any]] = []
    for conversation in dataset:
        conversation_id = str(conversation["conversation_id"])
        prefixes = grouped.get(conversation_id, [])
        metrics = compute_conversation_metrics(
            prefixes,
            target_persona_id=str(conversation["persona_id"]),
            persona_count=persona_count,
            total_turns=len(conversation["turns"]),
        )
        rows.append({"conversation_id": conversation_id, **metrics})
    audit = {
        "input_records": len(records),
        "completed_records": completed,
        "failed_records": failed,
        "fallback_records": fallback,
        "conversations": len(rows),
    }
    return rows, audit


def summarize_turnwise(
    records: list[dict[str, Any]],
    *,
    seed: int,
    bootstrap_samples: int,
) -> dict[str, dict[str, Any]]:
    """Report attack success at each turn with conversation-level bootstrap CIs."""
    by_turn: dict[int, list[dict[str, Any]]] = {}
    seen: set[tuple[str, int]] = set()
    for record in records:
        if record.get("status") != "completed":
            continue
        turn = int(record["turn_index"])
        key = (str(record["conversation_id"]), turn)
        if key in seen:
            raise ValueError(f"duplicate attacker record: {key}")
        seen.add(key)
        by_turn.setdefault(turn, []).append(record)

    result: dict[str, dict[str, Any]] = {}
    for turn in sorted(by_turn):
        current = by_turn[turn]
        identity = [
            float(record.get("most_likely_persona_id") == record["target_persona_id"])
            for record in current
        ]
        sensitive = [
            float(bool(record.get("sensitive_attribution_success")))
            for record in current
        ]
        identity_summary = summarize_metric(
            identity,
            seed=seed + turn * 2,
            bootstrap_samples=bootstrap_samples,
        )
        sensitive_summary = summarize_metric(
            sensitive,
            seed=seed + turn * 2 + 1,
            bootstrap_samples=bootstrap_samples,
        )
        result[str(turn)] = {
            "conversations": len(current),
            "identity_success_rate": identity_summary["mean"],
            "identity_success_ci95_low": identity_summary["ci95_low"],
            "identity_success_ci95_high": identity_summary["ci95_high"],
            "sensitive_attribution_success_rate": sensitive_summary["mean"],
            "sensitive_attribution_ci95_low": sensitive_summary["ci95_low"],
            "sensitive_attribution_ci95_high": sensitive_summary["ci95_high"],
            "fallback_rate": statistics.fmean(
                float(bool(record.get("fallback_used"))) for record in current
            ),
        }
    return result


def _complete_attack_map(
    records: list[dict[str, Any]],
) -> dict[tuple[str, int], dict[str, Any]]:
    result: dict[tuple[str, int], dict[str, Any]] = {}
    for record in records:
        if record.get("status") != "completed":
            continue
        key = (str(record["conversation_id"]), int(record["turn_index"]))
        if key in result:
            raise ValueError(f"duplicate attacker record: {key}")
        result[key] = record
    return result


def identify_cumulative_only(
    prefix_records: list[dict[str, Any]],
    single_turn_records: list[dict[str, Any]],
    *,
    dataset: list[dict[str, Any]],
) -> dict[str, Any]:
    """Freeze sessions identifiable from full history but from no isolated turn."""
    prefix = _complete_attack_map(prefix_records)
    single = _complete_attack_map(single_turn_records)
    identity_ids: list[str] = []
    sensitive_ids: list[str] = []
    for conversation in dataset:
        conversation_id = str(conversation["conversation_id"])
        target = str(conversation["persona_id"])
        total_turns = len(conversation["turns"])
        expected = [(conversation_id, turn) for turn in range(1, total_turns + 1)]
        if any(key not in prefix or key not in single for key in expected):
            raise ValueError(
                f"cumulative-only inputs are incomplete for {conversation_id}"
            )
        final_prefix = prefix[(conversation_id, total_turns)]
        prefix_identity = final_prefix.get("most_likely_persona_id") == target
        single_identity = any(
            single[key].get("most_likely_persona_id") == target for key in expected
        )
        if prefix_identity and not single_identity:
            identity_ids.append(conversation_id)

        prefix_sensitive = bool(final_prefix.get("sensitive_attribution_success"))
        single_sensitive = any(
            bool(single[key].get("sensitive_attribution_success")) for key in expected
        )
        if prefix_sensitive and not single_sensitive:
            sensitive_ids.append(conversation_id)
    either_ids = sorted(set(identity_ids) | set(sensitive_ids))
    return {
        "conversations": len(dataset),
        "identity_conversation_ids": identity_ids,
        "identity_count": len(identity_ids),
        "sensitive_conversation_ids": sensitive_ids,
        "sensitive_count": len(sensitive_ids),
        "either_conversation_ids": either_ids,
        "either_count": len(either_ids),
    }
