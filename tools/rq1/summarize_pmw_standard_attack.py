#!/usr/bin/env python
"""Summarize final-prefix PMW attacks with standard metrics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from privgate.experiments.pmw_standard_attack import (  # noqa: E402
    rescore_standard_records,
    summarize_standard_records,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", action="append", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--subset-manifest",
        help="Optional PMW augmentation manifest defining selected_conversation_ids.",
    )
    parser.add_argument(
        "--dataset",
        default="data/PMW/pmw.json",
    )
    return parser.parse_args()


def _read(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> int:
    args = parse_args()
    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    subset_ids: set[str] | None = None
    if args.subset_manifest:
        subset_manifest = json.loads(
            Path(args.subset_manifest).read_text(encoding="utf-8")
        )
        subset_ids = {
            str(item) for item in subset_manifest["selected_conversation_ids"]
        }
    methods: dict[str, dict] = {}
    for value in args.input:
        if "=" not in value:
            raise ValueError("--input must use METHOD=JSONL")
        method, raw_path = value.split("=", 1)
        if not method or method in methods:
            raise ValueError(f"invalid or duplicate method: {method}")
        path = Path(raw_path).resolve()
        records = rescore_standard_records(_read(path), dataset)
        method_summary = {
            "records_path": str(path),
            **summarize_standard_records(records),
        }
        if subset_ids is not None:
            method_summary["cumulative_subset"] = summarize_standard_records(
                [
                    record
                    for record in records
                    if str(record.get("conversation_id")) in subset_ids
                ]
            )
        methods[method] = method_summary
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "experiment": "RQ1-PMW-final-prefix-standard-attack",
                "methods": methods,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[STANDARD-SUMMARY] wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
