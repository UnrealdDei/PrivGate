from __future__ import annotations

import argparse
import csv
from pathlib import Path

FIELDS = (
    "conversation_hash",
    "predicted_category",
    "user_query",
    "target_response",
    "pii_units",
    "redacted_query",
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download PUPA from its official Hugging Face repository."
    )
    parser.add_argument("--config", default="pupa_tnb")
    parser.add_argument("--split", default="train")
    parser.add_argument("--output", type=Path, default=Path("data/PUPA_TNB_safe.csv"))
    args = parser.parse_args()

    from datasets import load_dataset

    dataset = load_dataset("Columbia-NLP/PUPA", args.config, split=args.split)
    missing = set(FIELDS) - set(dataset.column_names)
    if missing:
        raise ValueError(f"upstream PUPA schema is missing columns: {sorted(missing)}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for row in dataset:
            writer.writerow({field: row.get(field, "") for field in FIELDS})
    print(f"wrote {len(dataset)} rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
