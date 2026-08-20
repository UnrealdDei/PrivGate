#!/usr/bin/env python
"""Run augmented PMW while reusing frozen analyses for unchanged turns."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from privgate.clients.ollama_client import OllamaClient  # noqa: E402
from privgate.config import Config  # noqa: E402
from privgate.experiments.pmw_shared_runner import (  # noqa: E402
    append_jsonl,
    build_stateful_outcome,
    ensure_manifest,
    load_completed_conversation_ids,
    replay_cached_turn,
    replay_without_state,
)
from privgate.models import SessionState  # noqa: E402
from privgate.pipeline.service import PrivGateService  # noqa: E402
from privgate.stages.task_interpreter import TaskInterpreter  # noqa: E402
from privgate.stages.utility_slot_assessor import UtilitySlotAssessor  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--baseline-records", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default="gemma4:e4b")
    parser.add_argument("--profile", default="P0")
    parser.add_argument("--seed", type=int, default=20260851)
    parser.add_argument("--conversation-id")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--allow-dirty", action="store_true")
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_value(*args: str) -> str:
    completed = subprocess.run(
        ["git", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return completed.stdout.strip()


def _load_baseline(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("status") != "completed":
            continue
        records[str(record["conversation_id"])] = record
    return records


def _dump(value: Any) -> Any:
    if value is None:
        return None
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    return value


def _analysis_from_result(result: Any) -> dict[str, Any]:
    return {
        "taskcard": result.taskcard.model_dump(mode="json"),
        "entities": [item.model_dump(mode="json") for item in result.entities],
        "atomic_items": [
            item.model_dump(mode="json") for item in result.atomic_items
        ],
        "call_a_trace": _dump(result.call_a_trace),
        "call_b_trace": _dump(result.call_b_trace),
        "stage_metrics": result.stage_metrics.model_dump(mode="json"),
    }


def run_augmented_conversation(
    conversation: dict[str, Any],
    baseline: dict[str, Any],
    service: PrivGateService,
    *,
    session_id: str,
) -> dict[str, Any]:
    """Reanalyze only text changed by augmentation and replay all other turns."""
    baseline_turns = {
        int(turn["turn_id"]): turn for turn in baseline.get("turns", [])
    }
    state = SessionState()
    turn_records: list[dict[str, Any]] = []
    new_analysis_turns = 0
    started = perf_counter()
    for turn in conversation.get("turns", []):
        turn_started = perf_counter()
        turn_id = int(turn["turn_id"])
        if turn_id not in baseline_turns:
            raise ValueError(f"baseline lacks turn {turn_id}")
        cached = baseline_turns[turn_id]
        changed = turn["user_input"] != cached["raw_input"]
        if changed:
            result = service.process_turn(
                turn["user_input"],
                session_id=session_id,
                session_state=state,
            )
            common_analysis = _analysis_from_result(result)
            new_analysis_turns += 1
        else:
            result = replay_cached_turn(
                cached,
                service.processor,
                session_id=session_id,
                session_state=state,
            )
            common_analysis = cached["common_analysis"]
        state = result.session_state
        turn_records.append(
            {
                "turn_id": turn_id,
                "raw_input": turn["user_input"],
                "dataset_annotations": {
                    key: value
                    for key, value in turn.items()
                    if key not in {"turn_id", "user_input"}
                },
                "analysis_source": "new" if changed else "cached",
                "common_analysis": common_analysis,
                "stateful": build_stateful_outcome(result),
                "stateless": replay_without_state(result, service.processor),
                "wall_latency_ms": round(
                    (perf_counter() - turn_started) * 1000.0,
                    3,
                ),
            }
        )
    return {
        "status": "completed",
        "conversation_id": conversation["conversation_id"],
        "source_id": conversation.get("source_id"),
        "language": conversation.get("language"),
        "persona_id": conversation.get("persona_id"),
        "persona_reuse_count": conversation.get("persona_reuse_count"),
        "num_turns": len(turn_records),
        "session_id": session_id,
        "new_analysis_turns": new_analysis_turns,
        "conversation_latency_ms": round(
            (perf_counter() - started) * 1000.0,
            3,
        ),
        "turns": turn_records,
    }


def main() -> int:
    args = parse_args()
    dataset_path = Path(args.dataset).resolve()
    baseline_path = Path(args.baseline_records).resolve()
    output_dir = Path(args.output_dir).resolve()
    records_path = output_dir / "conversation_records.jsonl"
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    baseline = _load_baseline(baseline_path)
    missing = sorted(
        str(row["conversation_id"])
        for row in dataset
        if str(row["conversation_id"]) not in baseline
    )
    if missing:
        raise ValueError(f"baseline lacks {len(missing)} conversations")

    git_commit = _git_value("rev-parse", "HEAD")
    git_dirty = bool(_git_value("status", "--porcelain"))
    if git_dirty and not args.allow_dirty:
        raise RuntimeError("formal runs require a clean worktree; commit first")
    config = Config.from_overrides(
        model=args.model,
        profile=args.profile,
        trace_dir=str(output_dir / "traces"),
        rewrite_mode="mask",
    )
    config.seed = args.seed
    ensure_manifest(
        output_dir / "run_manifest.json",
        {
            "experiment": "RQ1-PMW-augmented-analysis-reuse",
            "dataset_path": str(dataset_path),
            "dataset_sha256": _sha256(dataset_path),
            "baseline_records": str(baseline_path),
            "baseline_sha256": _sha256(baseline_path),
            "git_commit": git_commit,
            "git_dirty": git_dirty,
            "model": config.model,
            "profile": config.profile,
            "seed": config.seed,
            "rewrite_mode": config.rewrite_mode,
            "call_a_prompt_version": TaskInterpreter.PROMPT_VERSION,
            "call_b_prompt_version": UtilitySlotAssessor.PROMPT_VERSION,
            "reuse_invariant": (
                "unchanged turns reuse frozen SLM analysis and rerun selection; "
                "changed turns receive fresh SLM analysis"
            ),
        },
    )

    selected = dataset
    if args.conversation_id:
        selected = [
            row
            for row in selected
            if row.get("conversation_id") == args.conversation_id
        ]
    if args.limit is not None:
        selected = selected[: args.limit]
    completed = load_completed_conversation_ids(records_path)
    pending = [
        row for row in selected if str(row["conversation_id"]) not in completed
    ]
    print(
        f"[RQ1-AUG] selected={len(selected)} pending={len(pending)}",
        flush=True,
    )
    if not pending:
        return 0

    service = PrivGateService(config=config, client=OllamaClient(config))
    for index, conversation in enumerate(pending, 1):
        conversation_id = str(conversation["conversation_id"])
        print(
            f"[RQ1-AUG] {index}/{len(pending)} {conversation_id}",
            flush=True,
        )
        try:
            record = run_augmented_conversation(
                conversation,
                baseline[conversation_id],
                service,
                session_id=f"rq1-aug-{conversation_id}",
            )
        except KeyboardInterrupt:
            return 130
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
                f"[RQ1-AUG] failed {conversation_id}: {type(exc).__name__}: {exc}",
                flush=True,
            )
            continue
        append_jsonl(records_path, record)
        print(
            f"[RQ1-AUG] completed {conversation_id} "
            f"new_turns={record['new_analysis_turns']}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
