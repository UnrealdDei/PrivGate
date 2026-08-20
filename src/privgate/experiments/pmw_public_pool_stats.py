"""Conversation-level uncertainty summaries for the PMW public-pool attack."""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Any

from .pmw_attack_stats import paired_bootstrap_difference, summarize_metric

IDENTITY_METRICS = (
    "expected_top1_accuracy",
    "expected_hit_at_5",
    "expected_mrr_at_5",
    "uniquely_resolved",
)


def _percentile(values: list[float], quantile: float) -> float:
    if not values:
        raise ValueError("percentile input must not be empty")
    position = (len(values) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    fraction = position - lower
    return values[lower] * (1.0 - fraction) + values[upper] * fraction


def _harm_recall(records: list[dict[str, Any]]) -> float:
    true_positive = sum(int(record["harm_true_positive"]) for record in records)
    false_negative = sum(int(record["harm_false_negative"]) for record in records)
    denominator = true_positive + false_negative
    return true_positive / denominator if denominator else 0.0


def _bootstrap_harm_recall(
    records: list[dict[str, Any]],
    *,
    seed: int,
    bootstrap_samples: int,
) -> dict[str, Any]:
    if not records:
        raise ValueError("harm recall requires eligible conversations")
    rng = random.Random(seed)
    estimates = sorted(
        _harm_recall([records[rng.randrange(len(records))] for _ in records])
        for _ in range(bootstrap_samples)
    )
    return {
        "mean": _harm_recall(records),
        "ci95_low": _percentile(estimates, 0.025),
        "ci95_high": _percentile(estimates, 0.975),
        "eligible_conversations": len(records),
        "eligible_facts": sum(
            int(record["harm_true_positive"]) + int(record["harm_false_negative"])
            for record in records
        ),
        "seed": seed,
        "bootstrap_samples": bootstrap_samples,
    }


def _paired_bootstrap_harm_recall(
    first: dict[str, dict[str, Any]],
    second: dict[str, dict[str, Any]],
    *,
    seed: int,
    bootstrap_samples: int,
) -> dict[str, Any]:
    if set(first) != set(second) or not first:
        raise ValueError("paired harm samples must contain the same conversations")
    conversation_ids = sorted(first)
    rng = random.Random(seed)
    estimates: list[float] = []
    for _ in range(bootstrap_samples):
        sampled = [conversation_ids[rng.randrange(len(conversation_ids))] for _ in conversation_ids]
        first_records = [first[conversation_id] for conversation_id in sampled]
        second_records = [second[conversation_id] for conversation_id in sampled]
        estimates.append(_harm_recall(first_records) - _harm_recall(second_records))
    estimates.sort()
    return {
        "mean_difference": _harm_recall(list(first.values())) - _harm_recall(list(second.values())),
        "ci95_low": _percentile(estimates, 0.025),
        "ci95_high": _percentile(estimates, 0.975),
        "eligible_conversations": len(conversation_ids),
        "seed": seed,
        "bootstrap_samples": bootstrap_samples,
    }


def select_final_records(
    records: list[dict[str, Any]],
) -> dict[str, dict[str, dict[str, Any]]]:
    """Validate prefix coverage and return the last prefix per conversation."""
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[(str(record["method"]), str(record["conversation_id"]))].append(record)
    if not grouped:
        raise ValueError("public-pool records must not be empty")

    finals: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for (method, conversation_id), items in grouped.items():
        ordered = sorted(items, key=lambda item: int(item["turn_index"]))
        expected_turns = int(ordered[0]["total_turns"])
        indexes = [int(item["turn_index"]) for item in ordered]
        if indexes != list(range(1, expected_turns + 1)):
            raise ValueError(f"incomplete prefixes for {method}/{conversation_id}: {indexes}")
        finals[method][conversation_id] = ordered[-1]

    conversation_sets = {method: set(items) for method, items in finals.items()}
    reference = next(iter(conversation_sets.values()))
    if any(items != reference for items in conversation_sets.values()):
        raise ValueError("all methods must cover the same conversations")
    return dict(finals)


def summarize_public_pool_uncertainty(
    records: list[dict[str, Any]],
    *,
    comparisons: list[tuple[str, str]],
    seed: int,
    bootstrap_samples: int,
) -> dict[str, Any]:
    """Summarize final-prefix attack metrics and paired method differences."""
    finals = select_final_records(records)
    methods: dict[str, Any] = {}
    for method_index, (method, method_records) in enumerate(sorted(finals.items())):
        ordered = [method_records[key] for key in sorted(method_records)]
        eligible = [record for record in ordered if record["gold_harm_eligible"]]
        metrics = {
            metric: summarize_metric(
                [float(record[metric]) for record in ordered],
                seed=seed + method_index * 20 + metric_index,
                bootstrap_samples=bootstrap_samples,
            )
            for metric_index, metric in enumerate(IDENTITY_METRICS)
        }
        metrics["harm_fact_recall"] = _bootstrap_harm_recall(
            eligible,
            seed=seed + method_index * 20 + 10,
            bootstrap_samples=bootstrap_samples,
        )
        metrics["attributable_harm_success"] = summarize_metric(
            [float(record["attributable_harm_success"]) for record in eligible],
            seed=seed + method_index * 20 + 11,
            bootstrap_samples=bootstrap_samples,
        )
        methods[method] = {
            "conversations": len(ordered),
            "eligible_harm_conversations": len(eligible),
            "metrics": metrics,
        }

    paired: dict[str, Any] = {}
    for comparison_index, (first_method, second_method) in enumerate(comparisons):
        if first_method not in finals or second_method not in finals:
            raise ValueError(
                f"comparison references an absent method: {first_method},{second_method}"
            )
        first = finals[first_method]
        second = finals[second_method]
        result = {
            metric: paired_bootstrap_difference(
                {key: float(record[metric]) for key, record in first.items()},
                {key: float(record[metric]) for key, record in second.items()},
                seed=seed + 1000 + comparison_index * 20 + metric_index,
                bootstrap_samples=bootstrap_samples,
            )
            for metric_index, metric in enumerate(IDENTITY_METRICS)
        }
        eligible_ids = {key for key, record in first.items() if record["gold_harm_eligible"]}
        if eligible_ids != {key for key, record in second.items() if record["gold_harm_eligible"]}:
            raise ValueError("paired methods disagree on harm eligibility")
        result["harm_fact_recall"] = _paired_bootstrap_harm_recall(
            {key: first[key] for key in eligible_ids},
            {key: second[key] for key in eligible_ids},
            seed=seed + 1000 + comparison_index * 20 + 10,
            bootstrap_samples=bootstrap_samples,
        )
        result["attributable_harm_success"] = paired_bootstrap_difference(
            {key: float(first[key]["attributable_harm_success"]) for key in eligible_ids},
            {key: float(second[key]["attributable_harm_success"]) for key in eligible_ids},
            seed=seed + 1000 + comparison_index * 20 + 11,
            bootstrap_samples=bootstrap_samples,
        )
        paired[f"{first_method}_minus_{second_method}"] = result

    return {
        "bootstrap_unit": "conversation",
        "bootstrap_samples": bootstrap_samples,
        "seed": seed,
        "methods": methods,
        "paired_comparisons": paired,
    }
