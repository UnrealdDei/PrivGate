"""Unified RQ2 utility and role-retention statistics."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from .pmw_attack_stats import paired_bootstrap_difference, summarize_metric

ROLES = ("MUST", "RELATED", "IRRELEVANT")


def mcnemar_exact(method_only_correct: int, raw_only_correct: int) -> float:
    """Return the two-sided exact binomial McNemar p-value."""
    if method_only_correct < 0 or raw_only_correct < 0:
        raise ValueError("discordant counts must be non-negative")
    discordant = method_only_correct + raw_only_correct
    if discordant == 0:
        return 1.0
    tail = min(method_only_correct, raw_only_correct)
    probability = sum(
        math.comb(discordant, successes) for successes in range(tail + 1)
    ) / (2**discordant)
    return min(1.0, 2.0 * probability)


def summarize_medqa(
    methods: dict[str, dict[int, dict[str, Any]]],
    *,
    expected_indices: list[int],
    seed: int,
    bootstrap_samples: int,
) -> dict[str, Any]:
    """Summarize fixed-denominator MedQA accuracy and paired differences."""
    if "raw" not in methods:
        raise ValueError("MedQA summary requires Raw")
    expected = set(expected_indices)
    for method, records in methods.items():
        if set(records) != expected:
            raise ValueError(f"{method} does not match the frozen MedQA sample set")

    outcomes: dict[str, dict[int, float]] = {}
    method_summary: dict[str, Any] = {}
    for method_index, (method, records) in enumerate(methods.items()):
        values = {
            index: float(bool(records[index].get("correct")))
            for index in expected_indices
        }
        outcomes[method] = values
        metric = summarize_metric(
            list(values.values()),
            seed=seed + method_index,
            bootstrap_samples=bootstrap_samples,
        )
        answered = sum(bool(records[index].get("answered")) for index in expected_indices)
        method_summary[method] = {
            "samples": len(expected_indices),
            "answered": answered,
            "correct": int(sum(values.values())),
            "accuracy": metric["mean"],
            "ci95_low": metric["ci95_low"],
            "ci95_high": metric["ci95_high"],
            "failure_or_missing_answer_rate": (
                (len(expected_indices) - answered) / len(expected_indices)
                if expected_indices
                else 0.0
            ),
        }

    paired: dict[str, Any] = {}
    raw = outcomes["raw"]
    for method_index, (method, values) in enumerate(outcomes.items()):
        if method == "raw":
            continue
        method_only = sum(values[index] > raw[index] for index in expected_indices)
        raw_only = sum(raw[index] > values[index] for index in expected_indices)
        paired[method] = {
            "accuracy_difference": paired_bootstrap_difference(
                {str(index): values[index] for index in expected_indices},
                {str(index): raw[index] for index in expected_indices},
                seed=seed + 100 + method_index,
                bootstrap_samples=bootstrap_samples,
            ),
            "discordant": {
                "method_only_correct": method_only,
                "raw_only_correct": raw_only,
            },
            "mcnemar_exact_two_sided_p": mcnemar_exact(method_only, raw_only),
        }
    return {
        "sample_count": len(expected_indices),
        "methods": method_summary,
        "paired_vs_raw": paired,
    }


def _contains_exact_value(
    text: str, value: str, *, source_text: str | None = None
) -> bool:
    value = value.strip()
    if not value:
        return False
    escaped = re.escape(value)
    bounded = escaped
    single_token = not any(char.isspace() for char in value)
    if (
        value.isascii()
        and single_token
        and (value[0].isalnum() or value[0] == "_")
    ):
        bounded = rf"(?<!\w){bounded}"
    if (
        value.isascii()
        and single_token
        and (value[-1].isalnum() or value[-1] == "_")
    ):
        bounded = rf"{bounded}(?!\w)"
    if (
        source_text is not None
        and bounded != escaped
        and re.search(bounded, source_text, re.IGNORECASE) is None
        and re.search(escaped, source_text, re.IGNORECASE) is not None
    ):
        bounded = escaped
    return re.search(bounded, text, re.IGNORECASE) is not None


def summarize_role_retention(
    samples: list[dict[str, Any]],
    *,
    methods: list[str],
) -> dict[str, Any]:
    """Measure exact raw-value retention using current PrivGate role labels."""
    totals: Counter[str] = Counter()
    retained: dict[str, Counter[str]] = {method: Counter() for method in methods}
    failures = 0
    classified = 0
    for sample in samples:
        if sample.get("analysis_failure"):
            failures += 1
            continue
        classified += 1
        texts = sample.get("texts_by_method") or {}
        if any(method not in texts for method in methods):
            raise ValueError("role-retention sample is missing a method text")
        source_text = str(texts.get("raw") or "")
        for item in sample.get("atomic_items") or []:
            role = str(item.get("relevance") or "")
            if role not in ROLES:
                raise ValueError(f"unknown task-utility role: {role}")
            value = str(item.get("text") or "")
            totals[role] += 1
            for method in methods:
                retained[method][role] += int(
                    _contains_exact_value(
                        str(texts[method] or ""),
                        value,
                        source_text=source_text,
                    )
                )

    method_summary: dict[str, Any] = {}
    for method in methods:
        by_role = {role: retained[method][role] for role in ROLES}
        method_summary[method] = {
            "retained_raw_facts": sum(by_role.values()),
            "retained_by_role": by_role,
            "retention_rate_by_role": {
                role: retained[method][role] / totals[role] if totals[role] else 0.0
                for role in ROLES
            },
        }
    return {
        "samples": len(samples),
        "classified_samples": classified,
        "analysis_failures": failures,
        "atomic_facts_by_role": {role: totals[role] for role in ROLES},
        "methods": method_summary,
        "retention_definition": (
            "case-insensitive exact raw-value occurrence with source-aware "
            "ASCII token boundaries"
        ),
    }
