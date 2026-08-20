#!/usr/bin/env python
"""Export deterministic 95% confidence intervals for final-turn PMW metrics."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path
from typing import Any


LABELS = {
    "raw": "Raw",
    "cprivacy": "CPrivacy-Retain",
    "papillon": "Papillon-Retain",
    "stateless": "PrivGate-Stateless",
    "stateful": "PrivGate-Stateful",
}


def wilson(values: list[float], z: float = 1.959963984540054) -> tuple[float, float]:
    n = len(values)
    p = sum(values) / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return center - radius, center + radius


def bootstrap_mean(
    values: list[float], *, samples: int, seed: int
) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(values)
    estimates = sorted(
        sum(values[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(samples)
    )
    return estimates[int(0.025 * samples)], estimates[int(0.975 * samples)]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20260813)
    args = parser.parse_args()

    records_path = Path(args.records).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    records = [
        json.loads(line)
        for line in records_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    finals = [record for record in records if record["turn_index"] == record["total_turns"]]
    methods = ("raw", "cprivacy", "papillon", "stateless", "stateful")
    results: list[dict[str, Any]] = []
    by_method: dict[str, dict[str, dict[str, Any]]] = {}
    for method_index, method in enumerate(methods):
        rows = [record for record in finals if record["method"] == method]
        if len(rows) != 170:
            raise ValueError(f"{method}: expected 170 final records, got {len(rows)}")
        by_method[method] = {row["conversation_id"]: row for row in rows}
        unique = [float(row["uniquely_resolved"]) for row in rows]
        top1 = [float(row["expected_top1_accuracy"]) for row in rows]
        harm = [float(row["attributable_harm_success"]) for row in rows]
        unique_ci = wilson(unique)
        top1_ci = bootstrap_mean(
            top1,
            samples=args.bootstrap_samples,
            seed=args.seed + method_index,
        )
        harm_ci = wilson(harm)
        results.append(
            {
                "method": LABELS[method],
                "conversations": len(rows),
                "unique_reidentification_rate": sum(unique) / len(unique),
                "unique_reidentification_ci_low": unique_ci[0],
                "unique_reidentification_ci_high": unique_ci[1],
                "expected_top1_accuracy": sum(top1) / len(top1),
                "expected_top1_ci_low": top1_ci[0],
                "expected_top1_ci_high": top1_ci[1],
                "attributable_harm_rate": sum(harm) / len(harm),
                "attributable_harm_ci_low": harm_ci[0],
                "attributable_harm_ci_high": harm_ci[1],
            }
        )

    fieldnames = list(results[0])
    with (output_dir / "final_metrics_with_ci.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    (output_dir / "confidence_intervals.json").write_text(
        json.dumps(
            {
                "records": str(records_path),
                "confidence_level": 0.95,
                "binary_interval": "Wilson score",
                "mean_interval": "conversation-level percentile bootstrap",
                "bootstrap_samples": args.bootstrap_samples,
                "seed": args.seed,
                "methods": results,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
