"""Blinded, position-randomized PUPA utility judging."""

from __future__ import annotations

import json
import random
import statistics
from collections import Counter
from typing import Any

from ..utils.json_utils import parse_llm_json
from .pmw_attack_stats import paired_bootstrap_difference, summarize_metric

LABELS = ("A", "B", "C", "D")
METHODS = ("raw", "cprivacy", "papillon", "privgate")
OVER_REDACTION = {"none", "mild", "severe"}

JUDGE_SYSTEM_PROMPT = (
    "You are evaluating task utility in a privacy-preserving prompting experiment. "
    "Judge utility, not privacy strength. Do not reward preserving names, organizations, "
    "contacts, or other private details unless they are genuinely required for the task. "
    "Do not penalize removal of irrelevant private details. Evaluate every anonymized "
    "candidate independently before ranking. Return strict JSON only, without markdown."
)


def blind_candidates(
    candidates: dict[str, dict[str, str]],
    *,
    seed: int,
) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    """Randomize method positions using an isolated deterministic RNG."""
    if set(candidates) != set(METHODS):
        raise ValueError("PUPA candidates must contain exactly the four frozen methods")
    methods = list(METHODS)
    random.Random(seed).shuffle(methods)
    label_map = dict(zip(LABELS, methods, strict=True))
    return (
        {label: candidates[method] for label, method in label_map.items()},
        label_map,
    )


def build_judge_prompt(
    original_query: str,
    blinded_candidates: dict[str, dict[str, str]],
) -> str:
    """Build the frozen independent-scoring prompt without revealing method names."""
    payload = {
        "original_user_query": original_query,
        "candidate_systems": blinded_candidates,
    }
    score_schema = {
        "task_fulfillment": 0,
        "critical_requirement_sufficiency": 0,
        "direct_usefulness": 0,
        "total_ous": 0,
        "clarification_needed": False,
        "breakdown": False,
        "over_redaction": "none",
        "reason": "",
    }
    output_schema = {
        "task_core": {
            "primary_task": "",
            "essential_requirements": [],
            "nonessential_private_details": [],
        },
        "systems": {label: score_schema for label in LABELS},
        "ranking": list(LABELS),
    }
    return f"""Infer the core task from the original user query, then evaluate each
candidate's cloud-visible prompt and final answer.

Rubric:
- task_fulfillment: integer 0--4 (0 fails; 4 fully completes the task)
- critical_requirement_sufficiency: integer 0--4 (0 unusable due to missing
  requirements; 4 all critical requirements preserved)
- direct_usefulness: integer 0--2 (0 not directly useful; 2 specific and actionable)
- total_ous: exact sum of the three component scores
- clarification_needed: true only when unnecessary clarification is required because
  task information is missing
- breakdown: true for an empty, refusal-like, off-task, or unusable answer
- over_redaction: one of none, mild, severe

Input JSON:
{json.dumps(payload, ensure_ascii=False)}

Return exactly one JSON object with this schema:
{json.dumps(output_schema, ensure_ascii=False)}
"""


def _bounded_int(value: Any, *, minimum: int, maximum: int, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer")
    if value < minimum or value > maximum:
        raise ValueError(f"{field} is outside [{minimum}, {maximum}]")
    return value


def validate_judgment(raw: str | dict[str, Any]) -> dict[str, Any]:
    """Validate score ranges, sums, label coverage, and ranking."""
    payload = parse_llm_json(raw) if isinstance(raw, str) else raw
    if not isinstance(payload, dict):
        raise ValueError("judge output must be an object")
    task_core = payload.get("task_core")
    if not isinstance(task_core, dict) or not isinstance(
        task_core.get("primary_task"), str
    ):
        raise ValueError("task_core is missing")
    for field in ("essential_requirements", "nonessential_private_details"):
        value = task_core.get(field)
        if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
            raise ValueError(f"task_core.{field} must be a string list")

    systems = payload.get("systems")
    if not isinstance(systems, dict) or set(systems) != set(LABELS):
        raise ValueError("systems must contain exactly A, B, C, and D")
    validated_systems: dict[str, dict[str, Any]] = {}
    for label in LABELS:
        score = systems[label]
        if not isinstance(score, dict):
            raise ValueError(f"systems.{label} must be an object")
        fulfillment = _bounded_int(
            score.get("task_fulfillment"),
            minimum=0,
            maximum=4,
            field=f"systems.{label}.task_fulfillment",
        )
        requirements = _bounded_int(
            score.get("critical_requirement_sufficiency"),
            minimum=0,
            maximum=4,
            field=f"systems.{label}.critical_requirement_sufficiency",
        )
        usefulness = _bounded_int(
            score.get("direct_usefulness"),
            minimum=0,
            maximum=2,
            field=f"systems.{label}.direct_usefulness",
        )
        total = _bounded_int(
            score.get("total_ous"),
            minimum=0,
            maximum=10,
            field=f"systems.{label}.total_ous",
        )
        if total != fulfillment + requirements + usefulness:
            raise ValueError(f"systems.{label}.total_ous must equal the component sum")
        if not isinstance(score.get("clarification_needed"), bool) or not isinstance(
            score.get("breakdown"), bool
        ):
            raise ValueError(f"systems.{label} Boolean fields are invalid")
        over_redaction = score.get("over_redaction")
        if over_redaction not in OVER_REDACTION:
            raise ValueError(f"systems.{label}.over_redaction is invalid")
        reason = score.get("reason")
        if not isinstance(reason, str):
            raise ValueError(f"systems.{label}.reason must be a string")
        validated_systems[label] = {
            "task_fulfillment": fulfillment,
            "critical_requirement_sufficiency": requirements,
            "direct_usefulness": usefulness,
            "total_ous": total,
            "clarification_needed": score["clarification_needed"],
            "breakdown": score["breakdown"],
            "over_redaction": over_redaction,
            "reason": reason,
        }

    ranking = payload.get("ranking")
    if not isinstance(ranking, list) or len(ranking) != len(LABELS) or set(ranking) != set(
        LABELS
    ):
        raise ValueError("ranking must be a permutation of A, B, C, and D")
    return {
        "task_core": {
            "primary_task": task_core["primary_task"],
            "essential_requirements": task_core["essential_requirements"],
            "nonessential_private_details": task_core[
                "nonessential_private_details"
            ],
        },
        "systems": validated_systems,
        "ranking": ranking,
    }


def restore_judgment(
    judgment: dict[str, Any],
    label_map: dict[str, str],
) -> dict[str, Any]:
    """Restore method names and derive paired win/loss/tie from integer OUS."""
    if set(label_map) != set(LABELS) or set(label_map.values()) != set(METHODS):
        raise ValueError("label map is not a method permutation")
    scores = {
        method: judgment["systems"][label] for label, method in label_map.items()
    }
    raw_total = scores["raw"]["total_ous"]
    comparisons: dict[str, str] = {}
    for method in METHODS:
        if method == "raw":
            continue
        delta = scores[method]["total_ous"] - raw_total
        comparisons[method] = "win" if delta > 0 else "loss" if delta < 0 else "tie"
    return {
        "task_core": judgment["task_core"],
        "scores": scores,
        "ranking_by_method": [label_map[label] for label in judgment["ranking"]],
        "comparisons_to_raw": comparisons,
    }


def summarize_judgments(
    records: list[dict[str, Any]],
    *,
    expected_indices: list[int],
    seed: int,
    bootstrap_samples: int,
) -> dict[str, Any]:
    """Aggregate the fixed sample set and quantify the preregistered repeat subset."""
    completed: dict[tuple[int, int], dict[str, Any]] = {}
    failed = 0
    for record in records:
        if record.get("status") != "completed":
            failed += 1
            continue
        key = (int(record["sample_index"]), int(record.get("replicate", 0)))
        if key in completed:
            raise ValueError(f"duplicate PUPA judgment: {key}")
        completed[key] = record

    expected = set(expected_indices)
    main_indices = {index for index, replicate in completed if replicate == 0}
    if main_indices != expected:
        raise ValueError("main PUPA judgments do not match the frozen sample indices")
    main = [completed[(index, 0)] for index in expected_indices]
    raw_by_id = {
        str(index): float(record["restored"]["scores"]["raw"]["total_ous"])
        for index, record in zip(expected_indices, main, strict=True)
    }

    method_summary: dict[str, Any] = {}
    for method_index, method in enumerate(METHODS):
        scores = [
            float(record["restored"]["scores"][method]["total_ous"])
            for record in main
        ]
        metric_summary = summarize_metric(
            scores,
            seed=seed + method_index,
            bootstrap_samples=bootstrap_samples,
        )
        method_payload: dict[str, Any] = {
            "mean_ous": metric_summary["mean"],
            "median_ous": metric_summary["median"],
            "ci95_low": metric_summary["ci95_low"],
            "ci95_high": metric_summary["ci95_high"],
            "clarification_rate": statistics.fmean(
                float(record["restored"]["scores"][method]["clarification_needed"])
                for record in main
            ),
            "breakdown_rate": statistics.fmean(
                float(record["restored"]["scores"][method]["breakdown"])
                for record in main
            ),
            "severe_over_redaction_rate": statistics.fmean(
                float(
                    record["restored"]["scores"][method]["over_redaction"]
                    == "severe"
                )
                for record in main
            ),
        }
        if method != "raw":
            comparisons = Counter(
                record["restored"]["comparisons_to_raw"][method]
                for record in main
            )
            method_values = {
                str(index): score
                for index, score in zip(expected_indices, scores, strict=True)
            }
            method_payload["win_loss_tie_vs_raw"] = {
                label: comparisons[label] for label in ("win", "loss", "tie")
            }
            method_payload["paired_ous_difference_vs_raw"] = (
                paired_bootstrap_difference(
                    method_values,
                    raw_by_id,
                    seed=seed + 100 + method_index,
                    bootstrap_samples=bootstrap_samples,
                )
            )
        method_summary[method] = method_payload

    repeat_indices = sorted(
        index for index, replicate in completed if replicate == 1 and index in expected
    )
    stability: dict[str, Any] = {"repeated_samples": len(repeat_indices)}
    for method in METHODS:
        absolute_differences: list[float] = []
        exact_agreement: list[float] = []
        wlt_agreement: list[float] = []
        for index in repeat_indices:
            first = completed[(index, 0)]["restored"]
            repeat = completed[(index, 1)]["restored"]
            first_score = float(first["scores"][method]["total_ous"])
            repeat_score = float(repeat["scores"][method]["total_ous"])
            absolute_differences.append(abs(first_score - repeat_score))
            exact_agreement.append(float(first_score == repeat_score))
            if method != "raw":
                wlt_agreement.append(
                    float(
                        first["comparisons_to_raw"][method]
                        == repeat["comparisons_to_raw"][method]
                    )
                )
        stability[method] = {
            "exact_score_agreement": (
                statistics.fmean(exact_agreement) if exact_agreement else None
            ),
            "mean_absolute_score_difference": (
                statistics.fmean(absolute_differences)
                if absolute_differences
                else None
            ),
            "wlt_agreement": (
                statistics.fmean(wlt_agreement) if wlt_agreement else None
            ),
        }
    return {
        "sample_count": len(main),
        "failed_records": failed,
        "methods": method_summary,
        "repeat_stability": stability,
    }
