#!/usr/bin/env python
"""Replay RQ2 selector policies over complete PMW shared-analysis records."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from privgate.config import Config  # noqa: E402
from privgate.experiments.pmw_shared_runner import (  # noqa: E402
    append_jsonl,
    ensure_manifest,
    load_completed_conversation_ids,
)
from privgate.experiments.rq2_selector_ablation import (  # noqa: E402
    BinaryStrictSelector,
    MaxUtilitySelector,
    replay_conversation,
    summarize_ablation,
)
from privgate.stages.related_selector import RelatedSelector  # noqa: E402
from privgate.stages.risk_assessor import RiskAssessor  # noqa: E402

METHODS = ["binary_strict", "max_utility", "budget_aware"]
RQ2_PROFILE = "P0"
RQ2_TAU_I = 4.5
RQ2_TAU_H = 2.5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--analysis-records",
        default="runs/formal-rq1-pmw/conversation_records.jsonl",
    )
    parser.add_argument(
        "--dataset",
        default="data/PMW/pmw.json",
    )
    parser.add_argument("--output-dir", default="runs/formal-rq2-selector-ablation")
    parser.add_argument("--allow-dirty", action="store_true")
    return parser.parse_args()


def _git_value(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_latest_completed(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("status") == "completed" and record.get("conversation_id"):
            records[str(record["conversation_id"])] = record
    return records


def _validate_budget_replay(
    source: dict[str, Any], replay: dict[str, Any]
) -> None:
    for source_turn, replay_turn in zip(source["turns"], replay["turns"], strict=True):
        if source_turn.get("stateful", {}).get("failure_kind") == "analysis_failure":
            continue
        expected = source_turn["stateful"]
        actual = replay_turn["budget_aware"]
        if bool(expected["blocked"]) != bool(actual["conflict"]):
            raise ValueError(
                f"budget-aware replay conflict mismatch at turn {source_turn['turn_id']}"
            )
        if sorted(expected["selected_related_ids"]) != actual["selected_related_ids"]:
            raise ValueError(
                f"budget-aware replay selection mismatch at turn {source_turn['turn_id']}"
            )


def main() -> int:
    args = parse_args()
    analysis_path = Path(args.analysis_records).resolve()
    dataset_path = Path(args.dataset).resolve()
    output_dir = Path(args.output_dir).resolve()
    if not analysis_path.is_file() or not dataset_path.is_file():
        raise FileNotFoundError("PMW analysis records or dataset are missing")
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not isinstance(dataset, list):
        raise ValueError("PMW dataset root must be a list")
    source_records = _read_latest_completed(analysis_path)
    expected_ids = [str(item["conversation_id"]) for item in dataset]
    if set(source_records) != set(expected_ids):
        missing = sorted(set(expected_ids) - set(source_records))
        raise ValueError(
            f"shared-analysis input is incomplete: {len(source_records)}/{len(expected_ids)}; "
            f"first missing={missing[:3]}"
        )
    for item in dataset:
        source = source_records[str(item["conversation_id"])]
        if len(source["turns"]) != len(item["turns"]):
            raise ValueError(f"turn count mismatch for {item['conversation_id']}")

    commit = _git_value("rev-parse", "HEAD")
    dirty = bool(_git_value("status", "--porcelain"))
    if dirty and not args.allow_dirty:
        raise RuntimeError("formal runs require a clean worktree; commit first")
    config = Config.from_overrides(profile=RQ2_PROFILE, rewrite_mode="mask")
    risk_assessor = RiskAssessor(config)
    profile = risk_assessor.get_profile(RQ2_PROFILE)
    if (profile.tau_I, profile.tau_H) != (RQ2_TAU_I, RQ2_TAU_H):
        raise RuntimeError("RQ2 requires fixed thresholds tau_I=4.5 and tau_H=2.5")
    manifest = {
        "experiment": "RQ2-PMW-selector-ablation",
        "analysis_records_path": str(analysis_path),
        "analysis_records_sha256": _sha256(analysis_path),
        "analysis_manifest": json.loads(
            (analysis_path.parent / "run_manifest.json").read_text(encoding="utf-8")
        ),
        "dataset_path": str(dataset_path),
        "dataset_sha256": _sha256(dataset_path),
        "git_commit": commit,
        "git_dirty": dirty,
        "tau_I": profile.tau_I,
        "tau_H": profile.tau_H,
        "methods": METHODS,
        "comparison_invariant": (
            "All methods share frozen Call A/B atomic items and utilities; only "
            "the RELATED selection policy changes."
        ),
        "max_utility_objective": (
            "maximize sum of within-turn ordinal RELATED utilities under hard I/H thresholds"
        ),
        "budget_aware_objective": "current remaining-budget-aware selector",
    }
    ensure_manifest(output_dir / "run_manifest.json", manifest)

    selectors = {
        "binary_strict": BinaryStrictSelector(risk_assessor),
        "max_utility": MaxUtilitySelector(risk_assessor),
        "budget_aware": RelatedSelector(config, risk_assessor),
    }
    records_path = output_dir / "conversation_records.jsonl"
    completed = load_completed_conversation_ids(records_path)
    pending = [
        conversation_id
        for conversation_id in expected_ids
        if conversation_id not in completed
    ]
    print(
        f"[RQ2-SELECTOR] completed={len(completed)} pending={len(pending)}",
        flush=True,
    )
    for index, conversation_id in enumerate(pending, 1):
        source = source_records[conversation_id]
        try:
            replay = replay_conversation(
                source,
                selectors=selectors,
                risk_assessor=risk_assessor,
                profile_name=RQ2_PROFILE,
            )
            _validate_budget_replay(source, replay)
        except Exception as exc:
            append_jsonl(
                records_path,
                {
                    "status": "failed",
                    "conversation_id": conversation_id,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
            )
            print(
                f"[RQ2-SELECTOR] failed {conversation_id}: {type(exc).__name__}: {exc}",
                flush=True,
            )
            continue
        append_jsonl(records_path, replay)
        if index % 10 == 0 or index == len(pending):
            print(f"[RQ2-SELECTOR] completed={index}/{len(pending)}", flush=True)

    completed_after = _read_latest_completed(records_path)
    if set(completed_after) == set(expected_ids):
        ordered = [completed_after[conversation_id] for conversation_id in expected_ids]
        summary = {
            "experiment": "RQ2-PMW-selector-ablation-summary",
            "methods": summarize_ablation(ordered, methods=METHODS),
        }
        (output_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"[RQ2-SELECTOR] wrote {output_dir / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
