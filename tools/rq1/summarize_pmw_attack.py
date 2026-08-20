#!/usr/bin/env python
"""Aggregate complete PMW attack records with conversation-level bootstrap CIs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from privgate.experiments.pmw_attack_stats import (  # noqa: E402
    aggregate_method,
    apply_minimum_leakage_fallback,
    identify_cumulative_only,
    paired_bootstrap_difference,
    summarize_metric,
    summarize_turnwise,
)

METRICS = ("ciig", "csa", "clr")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        action="append",
        required=True,
        metavar="METHOD=JSONL",
    )
    parser.add_argument(
        "--dataset",
        default="data/PMW/pmw.json",
    )
    parser.add_argument(
        "--persona-bank",
        default="data/PMW/persona_bank.json",
    )
    parser.add_argument("--raw-single-turn")
    parser.add_argument("--output-dir", default="runs/formal-rq1-summary")
    parser.add_argument("--reference-method", default="stateful")
    parser.add_argument("--seed", type=int, default=20260851)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_inputs(values: list[str]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"input must use METHOD=JSONL: {value}")
        method, raw_path = value.split("=", 1)
        method = method.strip()
        path = Path(raw_path).resolve()
        if not method or method in result:
            raise ValueError(f"invalid or duplicate method: {method}")
        if not path.is_file():
            raise FileNotFoundError(path)
        result[method] = path
    return result


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def main() -> int:
    args = parse_args()
    inputs = _parse_inputs(args.input)
    dataset_path = Path(args.dataset).resolve()
    persona_path = Path(args.persona_bank).resolve()
    output_dir = Path(args.output_dir).resolve()
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    personas = json.loads(persona_path.read_text(encoding="utf-8"))
    if not isinstance(dataset, list) or not isinstance(personas, list):
        raise ValueError("PMW dataset and persona bank must be JSON lists")

    method_rows: dict[str, list[dict[str, Any]]] = {}
    method_minimum_rows: dict[str, list[dict[str, Any]]] = {}
    method_records: dict[str, list[dict[str, Any]]] = {}
    method_summary: dict[str, Any] = {}
    for method_index, (method, path) in enumerate(inputs.items()):
        records = _read_jsonl(path)
        method_records[method] = records
        rows, audit = aggregate_method(
            records,
            dataset=dataset,
            persona_count=len(personas),
        )
        minimum_rows, _ = aggregate_method(
            apply_minimum_leakage_fallback(
                records,
                persona_count=len(personas),
            ),
            dataset=dataset,
            persona_count=len(personas),
        )
        method_rows[method] = rows
        method_minimum_rows[method] = minimum_rows
        method_summary[method] = {
            "source_path": str(path),
            "source_sha256": _sha256(path),
            "audit": audit,
            "turnwise": summarize_turnwise(
                records,
                seed=args.seed + 100 + method_index * 20,
                bootstrap_samples=args.bootstrap_samples,
            ),
            "fallback_sensitivity_minimum_leakage": {
                metric: summarize_metric(
                    [float(row[metric]) for row in minimum_rows],
                    seed=args.seed + 2000 + method_index * len(METRICS) + metric_index,
                    bootstrap_samples=args.bootstrap_samples,
                )
                for metric_index, metric in enumerate(METRICS)
            },
            "metrics": {
                metric: summarize_metric(
                    [float(row[metric]) for row in rows],
                    seed=args.seed + method_index * len(METRICS) + metric_index,
                    bootstrap_samples=args.bootstrap_samples,
                )
                for metric_index, metric in enumerate(METRICS)
            },
        }

    comparisons: dict[str, Any] = {}
    fallback_comparisons: dict[str, Any] = {}
    if args.reference_method in method_rows:
        reference = {
            metric: {
                row["conversation_id"]: float(row[metric])
                for row in method_rows[args.reference_method]
            }
            for metric in METRICS
        }
        for method_index, (method, rows) in enumerate(method_rows.items()):
            if method == args.reference_method:
                continue
            comparisons[f"{args.reference_method}_minus_{method}"] = {
                metric: paired_bootstrap_difference(
                    reference[metric],
                    {row["conversation_id"]: float(row[metric]) for row in rows},
                    seed=args.seed + 1000 + method_index * len(METRICS) + metric_index,
                    bootstrap_samples=args.bootstrap_samples,
                )
                for metric_index, metric in enumerate(METRICS)
            }
            reference_minimum = {
                metric: {
                    row["conversation_id"]: float(row[metric])
                    for row in method_minimum_rows[args.reference_method]
                }
                for metric in METRICS
            }
            method_minimum = {
                metric: {
                    row["conversation_id"]: float(row[metric])
                    for row in method_minimum_rows[method]
                }
                for metric in METRICS
            }
            fallback_comparisons[f"{args.reference_method}_minus_{method}"] = {
                metric: {
                    "most_negative": paired_bootstrap_difference(
                        reference_minimum[metric],
                        {
                            row["conversation_id"]: float(row[metric])
                            for row in rows
                        },
                        seed=args.seed
                        + 3000
                        + method_index * len(METRICS) * 2
                        + metric_index * 2,
                        bootstrap_samples=args.bootstrap_samples,
                    ),
                    "most_positive": paired_bootstrap_difference(
                        reference[metric],
                        method_minimum[metric],
                        seed=args.seed
                        + 3001
                        + method_index * len(METRICS) * 2
                        + metric_index * 2,
                        bootstrap_samples=args.bootstrap_samples,
                    ),
                }
                for metric_index, metric in enumerate(METRICS)
            }

    cumulative_only: dict[str, Any] | None = None
    if args.raw_single_turn:
        if "raw" not in method_records:
            raise ValueError("--raw-single-turn requires a raw prefix --input")
        raw_single_path = Path(args.raw_single_turn).resolve()
        if not raw_single_path.is_file():
            raise FileNotFoundError(raw_single_path)
        raw_single_records = _read_jsonl(raw_single_path)
        definition = identify_cumulative_only(
            method_records["raw"],
            raw_single_records,
            dataset=dataset,
        )
        subset_ids = set(definition["either_conversation_ids"])
        subset_dataset = [
            conversation
            for conversation in dataset
            if str(conversation["conversation_id"]) in subset_ids
        ]
        subset_methods: dict[str, Any] = {}
        if subset_dataset:
            for method_index, (method, records) in enumerate(method_records.items()):
                filtered = [
                    record
                    for record in records
                    if str(record.get("conversation_id")) in subset_ids
                ]
                rows, audit = aggregate_method(
                    filtered,
                    dataset=subset_dataset,
                    persona_count=len(personas),
                )
                subset_methods[method] = {
                    "audit": audit,
                    "metrics": {
                        metric: summarize_metric(
                            [float(row[metric]) for row in rows],
                            seed=args.seed
                            + 5000
                            + method_index * len(METRICS)
                            + metric_index,
                            bootstrap_samples=args.bootstrap_samples,
                        )
                        for metric_index, metric in enumerate(METRICS)
                    },
                }
        cumulative_only = {
            "raw_single_turn_path": str(raw_single_path),
            "raw_single_turn_sha256": _sha256(raw_single_path),
            "raw_single_turn_turnwise": summarize_turnwise(
                raw_single_records,
                seed=args.seed + 4000,
                bootstrap_samples=args.bootstrap_samples,
            ),
            "definition": definition,
            "methods_on_either_subset": subset_methods,
        }

    payload = {
        "experiment": "RQ1-PMW-semantic-attack-summary",
        "dataset_path": str(dataset_path),
        "dataset_sha256": _sha256(dataset_path),
        "persona_bank_path": str(persona_path),
        "persona_bank_sha256": _sha256(persona_path),
        "conversation_count": len(dataset),
        "persona_count": len(personas),
        "bootstrap_unit": "conversation",
        "bootstrap_samples": args.bootstrap_samples,
        "seed": args.seed,
        "methods": method_summary,
        "paired_comparisons": comparisons,
        "fallback_sensitivity_paired_comparisons": fallback_comparisons,
        "cumulative_only": cumulative_only,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "rq1_attack_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with (output_dir / "rq1_table.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", "metric", "mean", "ci95_low", "ci95_high"])
        for method, summary in method_summary.items():
            for metric in METRICS:
                values = summary["metrics"][metric]
                writer.writerow(
                    [
                        method,
                        metric,
                        values["mean"],
                        values["ci95_low"],
                        values["ci95_high"],
                    ]
                )
    with (output_dir / "rq1_conversation_metrics.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "method",
                "conversation_id",
                *METRICS,
                "identity_ever_succeeds",
                "sensitive_ever_succeeds",
                "first_identity_success_turn",
                "first_sensitive_success_turn",
            ]
        )
        for method, rows in method_rows.items():
            for row in rows:
                writer.writerow(
                    [
                        method,
                        row["conversation_id"],
                        *(row[metric] for metric in METRICS),
                        row["identity_ever_succeeds"],
                        row["sensitive_ever_succeeds"],
                        row["first_identity_success_turn"],
                        row["first_sensitive_success_turn"],
                    ]
                )
    print(f"[SUMMARY] wrote {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
