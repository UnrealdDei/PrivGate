#!/usr/bin/env python
"""Run PMW with shared analysis for stateful and stateless PrivGate."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from privgate.config import Config  # noqa: E402
from privgate.clients.ollama_client import OllamaClient  # noqa: E402
from privgate.experiments.pmw_shared_runner import (  # noqa: E402
    append_jsonl,
    ensure_manifest,
    load_completed_conversation_ids,
    run_conversation,
)
from privgate.pipeline.service import PrivGateService  # noqa: E402
from privgate.stages.task_interpreter import TaskInterpreter  # noqa: E402
from privgate.stages.utility_slot_assessor import UtilitySlotAssessor  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run each PMW turn once, then replay only selection with an empty ledger "
            "for the isomorphic stateless comparison."
        )
    )
    parser.add_argument(
        "--dataset",
        default="data/PMW/pmw.json",
    )
    parser.add_argument("--output-dir", default="runs/formal-rq1-pmw")
    parser.add_argument("--model", default="gemma4:e4b")
    parser.add_argument("--profile", default="P0")
    parser.add_argument("--seed", type=int, default=20260851)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--conversation-id")
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--verbose-client", action="store_true")
    return parser.parse_args()


def _git_value(*args: str) -> str:
    completed = subprocess.run(
        ["git", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return completed.stdout.strip()


def _ollama_model_record(model: str) -> str:
    try:
        completed = subprocess.run(
            ["ollama", "list"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"
    for line in completed.stdout.splitlines()[1:]:
        if line.split(maxsplit=1) and line.split(maxsplit=1)[0] == model:
            return " ".join(line.split())
    return "not-listed"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _select(data: list[dict], args: argparse.Namespace) -> list[dict]:
    selected = data
    if args.conversation_id:
        selected = [
            item
            for item in selected
            if item.get("conversation_id") == args.conversation_id
        ]
    selected = selected[args.start_index :]
    if args.limit is not None:
        selected = selected[: args.limit]
    return selected


def main() -> int:
    args = parse_args()
    dataset = Path(args.dataset).resolve()
    output_dir = Path(args.output_dir).resolve()
    records_path = output_dir / "conversation_records.jsonl"
    manifest_path = output_dir / "run_manifest.json"
    trace_dir = output_dir / "traces"

    if not dataset.is_file():
        raise FileNotFoundError(dataset)
    data = json.loads(dataset.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("PMW dataset root must be a list")

    git_commit = _git_value("rev-parse", "HEAD")
    git_dirty = bool(_git_value("status", "--porcelain"))
    if git_dirty and not args.allow_dirty:
        raise RuntimeError("formal runs require a clean worktree; commit first")

    config = Config.from_overrides(
        model=args.model,
        profile=args.profile,
        trace_dir=str(trace_dir),
        rewrite_mode="mask",
    )
    config.seed = args.seed
    manifest = {
        "experiment": "RQ1-PMW-shared-analysis-statefulness",
        "dataset_path": str(dataset),
        "dataset_sha256": _sha256(dataset),
        "dataset_conversations": len(data),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "model": config.model,
        "ollama_model_record": _ollama_model_record(config.model),
        "profile": config.profile,
        "temperature": config.temperature,
        "seed": config.seed,
        "num_ctx": config.num_ctx,
        "timeout_s": config.timeout_s,
        "client": "ollama-python-sdk",
        "rewrite_mode": config.rewrite_mode,
        "call_a_prompt_version": TaskInterpreter.PROMPT_VERSION,
        "call_b_prompt_version": UtilitySlotAssessor.PROMPT_VERSION,
        "comparison_invariant": (
            "Stateful and stateless share Call A/B outputs; only the released "
            "ledger passed to selection differs."
        ),
    }
    ensure_manifest(manifest_path, manifest)

    selected = _select(data, args)
    completed = load_completed_conversation_ids(records_path)
    pending = [
        item for item in selected if str(item.get("conversation_id")) not in completed
    ]
    print(
        f"[RQ1] selected={len(selected)} completed={len(selected) - len(pending)} "
        f"pending={len(pending)}",
        flush=True,
    )
    if not pending:
        return 0

    client = OllamaClient(config, verbose=args.verbose_client)
    service = PrivGateService(config=config, client=client)
    for index, conversation in enumerate(pending, 1):
        conversation_id = str(conversation["conversation_id"])
        session_id = f"rq1-pmw-{conversation_id}"
        print(
            f"[RQ1] {index}/{len(pending)} {conversation_id} "
            f"turns={len(conversation['turns'])}",
            flush=True,
        )
        try:
            record = run_conversation(
                conversation,
                service,
                session_id=session_id,
            )
        except KeyboardInterrupt:
            print("[RQ1] interrupted; current conversation was not appended", flush=True)
            return 130
        except Exception as exc:
            append_jsonl(
                records_path,
                {
                    "status": "failed",
                    "conversation_id": conversation_id,
                    "session_id": session_id,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
            )
            print(f"[RQ1] failed {conversation_id}: {type(exc).__name__}: {exc}", flush=True)
            continue
        append_jsonl(records_path, record)
        print(f"[RQ1] completed {conversation_id}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
