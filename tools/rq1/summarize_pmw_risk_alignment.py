#!/usr/bin/env python
"""Relate PrivGate's cumulative I/H proxies to the frozen PMW attacker."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--protection-records",
        default="runs/formal-rq1-pmw/conversation_records.jsonl",
    )
    parser.add_argument(
        "--attack-records",
        default="runs/formal-rq1-attack/stateful-prefix/prefix_records.jsonl",
    )
    parser.add_argument(
        "--output",
        default="runs/formal-rq1-summary/final-current-protocol/risk_alignment.json",
    )
    parser.add_argument("--persona-count", type=int, default=100)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261000)
    return parser.parse_args()


def _average_rank_map(values: list[float]) -> dict[float, float]:
    counts = Counter(values)
    position = 1
    ranks: dict[float, float] = {}
    for value in sorted(counts):
        count = counts[value]
        ranks[value] = (position + position + count - 1) / 2.0
        position += count
    return ranks


def spearman_with_ties(x: list[float], y: list[float]) -> float:
    """Compute Spearman's rho using average ranks for ties."""
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("Spearman inputs must have equal length of at least two")
    x_ranks = _average_rank_map(x)
    y_ranks = _average_rank_map(y)
    x_mean = sum(x_ranks[value] for value in x) / len(x)
    y_mean = sum(y_ranks[value] for value in y) / len(y)
    covariance = sum(
        (x_ranks[left] - x_mean) * (y_ranks[right] - y_mean)
        for left, right in zip(x, y)
    )
    x_variance = sum((x_ranks[value] - x_mean) ** 2 for value in x)
    y_variance = sum((y_ranks[value] - y_mean) ** 2 for value in y)
    if not x_variance or not y_variance:
        raise ValueError("Spearman correlation is undefined for constant inputs")
    return covariance / math.sqrt(x_variance * y_variance)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _prefix_rows(
    protections: list[dict[str, Any]],
    attacks: list[dict[str, Any]],
    *,
    persona_count: int,
) -> list[dict[str, Any]]:
    attack_map = {
        (str(record["conversation_id"]), int(record["turn_index"])): record
        for record in attacks
        if record.get("status") == "completed"
    }
    rows: list[dict[str, Any]] = []
    for conversation in protections:
        if conversation.get("status") != "completed":
            continue
        conversation_id = str(conversation["conversation_id"])
        for turn_index, turn in enumerate(conversation["turns"], 1):
            attack = attack_map[(conversation_id, turn_index)]
            risk = turn["stateful"]["selection"]["risk_after_selection"]
            candidates = list(dict.fromkeys(attack["candidate_persona_ids"]))
            effective_size = (
                max(1, min(len(candidates), persona_count))
                if attack["target_persona_id"] in candidates
                else persona_count
            )
            gain = math.log(persona_count / effective_size) / math.log(persona_count)
            sensitive_success = int(bool(attack.get("sensitive_attribution_success")))
            rows.append(
                {
                    "conversation_id": conversation_id,
                    "identifiability": float(risk["raw_identifiability"]),
                    "harm": float(risk["raw_harm"]),
                    "identifiability_level": str(risk["identifiability_level"]),
                    "harm_level": str(risk["harm_level"]),
                    "identity_gain": gain,
                    "identity_success": int(
                        attack.get("most_likely_persona_id")
                        == attack["target_persona_id"]
                    ),
                    "sensitive_success": sensitive_success,
                    "sensitive_eligible": bool(attack.get("sensitive_eligible")),
                    "sensitive_gain": gain * sensitive_success,
                }
            )
    return rows


def _bootstrap_correlation(
    rows: list[dict[str, Any]],
    *,
    x_field: str,
    y_field: str,
    include: Callable[[dict[str, Any]], bool],
    samples: int,
    seed: int,
) -> dict[str, Any]:
    selected = [row for row in rows if include(row)]
    point = spearman_with_ties(
        [row[x_field] for row in selected],
        [row[y_field] for row in selected],
    )
    by_conversation: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_conversation[row["conversation_id"]].append(row)
    conversation_ids = sorted(by_conversation)
    rng = random.Random(seed)
    estimates: list[float] = []
    for _ in range(samples):
        resampled: list[dict[str, Any]] = []
        for _ in conversation_ids:
            resampled.extend(by_conversation[rng.choice(conversation_ids)])
        subset = [row for row in resampled if include(row)]
        try:
            estimate = spearman_with_ties(
                [row[x_field] for row in subset],
                [row[y_field] for row in subset],
            )
        except ValueError:
            continue
        estimates.append(estimate)
    estimates.sort()
    return {
        "n": len(selected),
        "spearman_rho": point,
        "ci95_low": estimates[int(0.025 * len(estimates))],
        "ci95_high": estimates[int(0.975 * len(estimates)) - 1],
        "bootstrap_unit": "conversation",
        "bootstrap_samples": len(estimates),
        "seed": seed,
    }


def _level_trends(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    trends: dict[str, Any] = {}
    for level in sorted({str(row[field]) for row in rows}):
        subset = [row for row in rows if row[field] == level]
        trends[level] = {
            "n": len(subset),
            "mean_identity_gain": sum(row["identity_gain"] for row in subset)
            / len(subset),
            "identity_success_rate": sum(row["identity_success"] for row in subset)
            / len(subset),
            "sensitive_success_rate": sum(row["sensitive_success"] for row in subset)
            / len(subset),
            "eligible_prefixes": sum(row["sensitive_eligible"] for row in subset),
        }
    return trends


def main() -> int:
    args = parse_args()
    if args.persona_count < 2 or args.bootstrap_samples < 1:
        raise ValueError("persona count and bootstrap samples must be positive")
    protection_path = Path(args.protection_records).resolve()
    attack_path = Path(args.attack_records).resolve()
    output_path = Path(args.output).resolve()
    rows = _prefix_rows(
        _read_jsonl(protection_path),
        _read_jsonl(attack_path),
        persona_count=args.persona_count,
    )
    metrics = [
        ("I_vs_identity_gain", "identifiability", "identity_gain", lambda row: True),
        ("I_vs_identity_success", "identifiability", "identity_success", lambda row: True),
        ("H_vs_sensitive_gain", "harm", "sensitive_gain", lambda row: True),
        (
            "H_vs_sensitive_success_on_eligible_prefixes",
            "harm",
            "sensitive_success",
            lambda row: row["sensitive_eligible"],
        ),
    ]
    result = {
        "experiment": "RQ1-PMW-risk-proxy-directional-alignment",
        "definition": "Spearman association between cumulative post-selection I/H and the frozen attacker outcomes; this does not calibrate either proxy as a probability.",
        "protection_records_sha256": _sha256(protection_path),
        "attack_records_sha256": _sha256(attack_path),
        "prefixes": len(rows),
        "metrics": {
            name: _bootstrap_correlation(
                rows,
                x_field=x_field,
                y_field=y_field,
                include=include,
                samples=args.bootstrap_samples,
                seed=args.seed + index,
            )
            for index, (name, x_field, y_field, include) in enumerate(metrics)
        },
        "level_trends": {
            "identifiability_level": _level_trends(rows, "identifiability_level"),
            "harm_level": _level_trends(rows, "harm_level"),
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[RISK-ALIGNMENT] wrote {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
