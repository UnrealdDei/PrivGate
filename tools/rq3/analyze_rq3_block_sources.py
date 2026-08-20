from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

from privgate.config import Config
from privgate.experiments.rq3_accumulation import analyze_block_sources
from privgate.experiments.rq3_closed_loop import load_latest_records
from privgate.stages.related_selector import RelatedSelector
from privgate.stages.risk_assessor import RiskAssessor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Classify saved RQ3 policy blocks using an empty-ledger replay."
    )
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config-root", type=Path)
    parser.add_argument("--profile", default="P0")
    return parser.parse_args()


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    args = parse_args()
    records_path = args.records.resolve()
    output_dir = args.output_dir.resolve()
    config_root = (
        args.config_root.resolve()
        if args.config_root
        else Path(__file__).resolve().parents[2] / "configs"
    )
    config = Config.from_overrides(profile=args.profile)
    assessor = RiskAssessor(config, config_root=config_root)
    selector = RelatedSelector(config, assessor)
    profile = assessor.get_profile(args.profile)
    records = load_latest_records(records_path)
    rows, summary = analyze_block_sources(
        records,
        selector=selector,
        profile_name=args.profile,
        tau_i=profile.tau_I,
        tau_h=profile.tau_H,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(
        output_dir / "run_manifest.json",
        {
            "records": {"path": str(records_path), "sha256": _sha256(records_path)},
            "profile": args.profile,
            "tau_I": profile.tau_I,
            "tau_H": profile.tau_H,
            "config_files": {
                name: {
                    "path": str(config_root / name),
                    "sha256": _sha256(config_root / name),
                }
                for name in (
                    "risk_weights.json",
                    "pair_synergy_I.json",
                    "policy_profiles.json",
                )
            },
            "replay": "saved current-turn analysis with an empty privacy ledger",
            "llm_calls": 0,
        },
    )
    _write_json(output_dir / "block_source_audit.json", rows)
    _write_json(output_dir / "summary.json", summary)
    csv_path = output_dir / "block_source_audit.csv"
    if rows:
        with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    else:
        csv_path.write_text("", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
