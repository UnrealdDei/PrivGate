#!/usr/bin/env python
"""Replay frozen PMW analyses with either privacy-risk axis disabled."""

from __future__ import annotations

import argparse
import hashlib
import json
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
    build_stateful_outcome,
    ensure_manifest,
    load_completed_conversation_ids,
    replay_cached_turn,
)
from privgate.models import SessionState  # noqa: E402
from privgate.pipeline.turn_processor import TurnProcessor  # noqa: E402
from privgate.stages.related_selector import RelatedSelector  # noqa: E402
from privgate.stages.related_utility_scorer import RelatedUtilityScorer  # noqa: E402
from privgate.stages.rewrite_engine import RewriteEngine  # noqa: E402
from privgate.stages.risk_assessor import RiskAssessor  # noqa: E402

DEFAULT_IDS = tuple(f"wc_synth_{index:04d}" for index in range(1, 6))
METHOD_AXES = {"without_i": {"I"}, "without_h": {"H"}}


class _ForbiddenLLMClient:
    """Fail immediately if deterministic replay unexpectedly calls a model."""

    def __init__(self, config: Config):
        self.config = config

    def generate(self, prompt: str) -> str:
        raise RuntimeError("axis-ablation replay must not call a local model")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        default="runs/rq1-related-challenge-170/dataset.json",
    )
    parser.add_argument(
        "--source-records",
        default=(
            "runs/rq1-related-challenge-170/privgate-p0-v1/"
            "conversation_records.jsonl"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="runs/rq1-related-challenge-170/axis-ablation-v1",
    )
    parser.add_argument("--profile", default="P0")
    parser.add_argument("--conversation-id", action="append")
    parser.add_argument("--all-conversations", action="store_true")
    parser.add_argument("--limit", type=int)
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_completed_records(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("status") == "completed":
            records[str(record["conversation_id"])] = record
    return records


def _select(dataset: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.limit is not None and args.limit < 1:
        raise ValueError("limit must be positive")
    requested = tuple(args.conversation_id or ())
    if args.all_conversations:
        selected = list(dataset)
    else:
        wanted = set(requested or DEFAULT_IDS)
        selected = [
            item for item in dataset if str(item.get("conversation_id")) in wanted
        ]
        found = {str(item.get("conversation_id")) for item in selected}
        if found != wanted:
            raise ValueError(f"conversation IDs missing from dataset: {sorted(wanted - found)}")
    if args.limit is not None:
        selected = selected[: args.limit]
    return selected


def _build_processor(config: Config, disabled_axes: set[str]) -> TurnProcessor:
    risk_assessor = RiskAssessor(config)
    client = _ForbiddenLLMClient(config)
    return TurnProcessor(
        task_interpreter=None,
        entity_extractor=None,
        utility_assessor=None,
        utility_scorer=RelatedUtilityScorer(),
        risk_assessor=risk_assessor,
        selector=RelatedSelector(
            config,
            risk_assessor,
            disabled_axes=disabled_axes,
        ),
        rewrite_engine=RewriteEngine(client, mode="mask"),
        trace_store=None,
        profile_name=config.profile,
    )


def _replay_conversation(
    conversation: dict[str, Any],
    source: dict[str, Any],
    processors: dict[str, TurnProcessor],
) -> dict[str, Any]:
    conversation_id = str(conversation["conversation_id"])
    source_turns = list(source.get("turns") or [])
    dataset_turns = list(conversation.get("turns") or [])
    if len(source_turns) != len(dataset_turns):
        raise ValueError("source and dataset turn counts differ")

    states = {method: SessionState() for method in processors}
    turn_records: list[dict[str, Any]] = []
    for cached_turn in source_turns:
        turn_record = {
            "turn_id": cached_turn["turn_id"],
            "raw_input": cached_turn["raw_input"],
            "dataset_annotations": cached_turn.get("dataset_annotations", {}),
            "common_analysis": cached_turn["common_analysis"],
        }
        for method, processor in processors.items():
            result = replay_cached_turn(
                cached_turn,
                processor,
                session_id=f"rq1-pmw-{method}-{conversation_id}",
                session_state=states[method],
            )
            turn_record[method] = build_stateful_outcome(result)
        turn_records.append(turn_record)

    return {
        "status": "completed",
        "conversation_id": conversation_id,
        "source_id": conversation.get("source_id"),
        "language": conversation.get("language"),
        "persona_id": conversation.get("persona_id"),
        "num_turns": len(turn_records),
        "local_model_calls": 0,
        "turns": turn_records,
    }


def main() -> int:
    args = parse_args()
    dataset_path = Path(args.dataset).resolve()
    source_path = Path(args.source_records).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    records_path = output_dir / "conversation_records.jsonl"

    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not isinstance(dataset, list):
        raise ValueError("dataset root must be a list")
    source_records = _load_completed_records(source_path)
    selected = _select(dataset, args)

    config = Config.from_overrides(profile=args.profile, rewrite_mode="mask")
    processors = {
        method: _build_processor(config, disabled_axes)
        for method, disabled_axes in METHOD_AXES.items()
    }
    ensure_manifest(
        output_dir / "run_manifest.json",
        {
            "experiment": "RQ1-PMW-I-H-axis-ablation",
            "dataset_path": str(dataset_path),
            "dataset_sha256": _sha256(dataset_path),
            "source_records": str(source_path),
            "source_sha256": _sha256(source_path),
            "profile": config.profile,
            "rewrite_mode": config.rewrite_mode,
            "methods": {
                method: sorted(disabled_axes)
                for method, disabled_axes in METHOD_AXES.items()
            },
            "analysis_reuse": "frozen common_analysis; no local model calls",
        },
    )

    completed = load_completed_conversation_ids(records_path)
    pending = [
        item for item in selected if str(item["conversation_id"]) not in completed
    ]
    print(
        f"[RQ1-AXIS] selected={len(selected)} "
        f"completed={len(selected) - len(pending)} pending={len(pending)}",
        flush=True,
    )
    for index, conversation in enumerate(pending, 1):
        conversation_id = str(conversation["conversation_id"])
        source = source_records.get(conversation_id)
        if source is None:
            raise ValueError(f"missing frozen analysis for {conversation_id}")
        try:
            record = _replay_conversation(conversation, source, processors)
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
                f"[RQ1-AXIS] failed {conversation_id}: {type(exc).__name__}: {exc}",
                flush=True,
            )
            continue
        append_jsonl(records_path, record)
        print(
            f"[RQ1-AXIS] completed={index}/{len(pending)} {conversation_id}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
