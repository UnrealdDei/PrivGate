#!/usr/bin/env python
"""Audit the archived Raw/CPrivacy/Papillon artifacts before RQ2 reuse."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from privgate.experiments.rq2_baseline_audit import audit_medqa, audit_pupa  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--medqa-csv", default="data/medqa_priv_1-100.csv")
    parser.add_argument("--pupa-csv", default="data/PUPA_TNB_safe.csv")
    parser.add_argument("--medqa-artifacts", required=True)
    parser.add_argument("--pupa-artifacts", required=True)
    parser.add_argument("--output", default="runs/formal-rq2/baseline_audit.json")
    args = parser.parse_args()

    report = {
        "audit_scope": (
            "Archived Raw, CPrivacy, and Papillon only; archived PrivGate is excluded."
        ),
        "medqa": audit_medqa(args.medqa_csv, args.medqa_artifacts),
        "pupa": audit_pupa(args.pupa_csv, args.pupa_artifacts),
    }
    report["all_reusable"] = report["medqa"]["reusable"] and report["pupa"]["reusable"]
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(output),
        "all_reusable": report["all_reusable"],
        "medqa_methods": report["medqa"]["methods"],
        "pupa_methods": report["pupa"]["methods"],
        "medqa_errors": len(report["medqa"]["errors"]),
        "pupa_errors": len(report["pupa"]["errors"]),
    }, ensure_ascii=False, indent=2))
    return 0 if report["all_reusable"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
