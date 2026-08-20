#!/usr/bin/env python
"""Summarize a frozen RQ3 latency benchmark."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default="runs/rq3-latency-30-v1")
    return parser.parse_args()


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (position - lower) * (ordered[upper] - ordered[lower])


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def summarize_method(
    model: str,
    method: str,
    turns: list[dict[str, Any]],
) -> dict[str, Any]:
    values = [float(turn[method]["latency_s"]) for turn in turns]
    failures = 0
    blocks = 0
    calls: list[int] = []
    for turn in turns:
        result = turn[method]
        blocks += int(bool(result.get("blocked")))
        if method == "privgate":
            failures += int(result.get("failure_kind") in {"analysis_failure", "exception"})
            calls.append(int(result.get("analysis_calls") or 0))
        elif method == "cprivacy":
            raw = result.get("raw_result") or {}
            failures += int(raw.get("analysis_failure") != "none")
            calls.append(len(raw.get("stage_calls") or []))
        else:
            failures += int(result.get("failure_kind") != "none")
            calls.append(1)
    return {
        "model": model,
        "method": method,
        "turns": len(values),
        "mean_s": round(statistics.fmean(values), 3),
        "p50_s": round(percentile(values, 0.50), 3),
        "p95_s": round(percentile(values, 0.95), 3),
        "valid_rate_pct": round(100.0 * (len(values) - failures) / len(values), 1),
        "blocked_turns": blocks,
        "mean_model_calls": round(statistics.fmean(calls), 2),
    }


def main() -> int:
    args = parse_args()
    run_dir = Path(args.run_dir).resolve()
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    expected_turns = int(manifest["selection"]["turns"])
    rows: list[dict[str, Any]] = []
    for model in manifest["models"]:
        model_dir = run_dir / model.replace(":", "__")
        baseline_records = load_jsonl(model_dir / "baseline_records.jsonl")
        privgate_records = load_jsonl(model_dir / "privgate_records.jsonl")
        baseline_turns = [turn for record in baseline_records for turn in record["turns"]]
        privgate_turns = [turn for record in privgate_records for turn in record["turns"]]
        if len(baseline_turns) != expected_turns or len(privgate_turns) != expected_turns:
            raise ValueError(
                f"{model} does not contain exactly {expected_turns} turns per method"
            )
        rows.extend(
            [
                summarize_method(model, "cprivacy", baseline_turns),
                summarize_method(model, "papillon", baseline_turns),
                summarize_method(model, "privgate", privgate_turns),
            ]
        )

    csv_path = run_dir / "latency_summary.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (run_dir / "latency_summary.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    headers = [
        "Model",
        "Method",
        "Mean (s)",
        "P50 (s)",
        "P95 (s)",
        "Valid (%)",
        "Blocked",
        "Calls/turn",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                str(value)
                for value in (
                    row["model"],
                    row["method"],
                    row["mean_s"],
                    row["p50_s"],
                    row["p95_s"],
                    row["valid_rate_pct"],
                    row["blocked_turns"],
                    row["mean_model_calls"],
                )
            )
            + " |"
        )
    (run_dir / "latency_summary.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
