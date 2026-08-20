#!/usr/bin/env python
"""Run the frozen closed-set PMW semantic attacker on prefixes or isolated turns."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dotenv import load_dotenv  # noqa: E402

from privgate.experiments.pmw_attack import (  # noqa: E402
    build_public_persona_bank,
    build_transmitted_history,
    evaluate_prefix,
    extract_service_inputs,
    sensitive_eligibility_by_turn,
)
from privgate.experiments.pmw_shared_runner import append_jsonl, ensure_manifest  # noqa: E402
from privgate.experiments.rq2_remote_evaluator import OpenAITextEvaluator  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["raw", "stateful", "stateless", "cprivacy", "papillon"], required=True)
    parser.add_argument("--view", choices=["prefix", "single-turn"], default="prefix")
    parser.add_argument("--dataset", default="data/PMW/pmw.json")
    parser.add_argument("--persona-bank", default="data/PMW/persona_bank.json")
    parser.add_argument("--protection-records")
    parser.add_argument("--output-dir")
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--attack-model", default="gpt-5.4")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-validation-attempts", type=int, default=2)
    parser.add_argument("--start-index", type=int, default=0)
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
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()


def _load_jsonl_map(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        if payload.get("status") == "completed" and payload.get("conversation_id"):
            records[str(payload["conversation_id"])] = payload
    return records


def _completed_keys(path: Path) -> set[tuple[str, int]]:
    if not path.exists():
        return set()
    completed: set[tuple[str, int]] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        if payload.get("status") == "completed":
            completed.add((str(payload["conversation_id"]), int(payload["turn_index"])))
    return completed


def main() -> int:
    args = parse_args()
    if args.workers < 1:
        raise ValueError("workers must be positive")
    dataset_path = Path(args.dataset).resolve()
    persona_path = Path(args.persona_bank).resolve()
    if not dataset_path.is_file() or not persona_path.is_file():
        raise FileNotFoundError("PMW dataset or persona bank is missing")
    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else (ROOT / "runs" / "formal-rq1-attack" / f"{args.method}-{args.view}").resolve()
    )
    records_path = output_dir / "prefix_records.jsonl"
    manifest_path = output_dir / "run_manifest.json"

    data = json.loads(dataset_path.read_text(encoding="utf-8"))
    personas = json.loads(persona_path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not isinstance(personas, list):
        raise ValueError("PMW inputs must be JSON lists")
    public_personas = build_public_persona_bank(personas)
    persona_ids = {persona["persona_id"] for persona in public_personas}

    protection_path: Path | None = None
    protection_records: dict[str, dict[str, Any]] = {}
    if args.method != "raw":
        if not args.protection_records:
            raise ValueError("non-raw methods require --protection-records")
        protection_path = Path(args.protection_records).resolve()
        if not protection_path.is_file():
            raise FileNotFoundError(protection_path)
        protection_records = _load_jsonl_map(protection_path)

    load_dotenv(Path(args.env_file), override=False)
    api_base = os.getenv("OPENAI_BASE_URL") or ""
    api_key = os.getenv("OPENAI_API_KEY") or ""
    if not api_base or not api_key:
        raise RuntimeError("remote attack API configuration is incomplete")

    git_commit = _git_value("rev-parse", "HEAD")
    git_dirty = bool(_git_value("status", "--porcelain"))
    if git_dirty and not args.allow_dirty:
        raise RuntimeError("formal runs require a clean worktree; commit first")
    manifest = {
        "experiment": "RQ1-PMW-semantic-linkage-attack",
        "method": args.method,
        "view": args.view,
        "dataset_path": str(dataset_path),
        "dataset_sha256": _sha256(dataset_path),
        "persona_bank_path": str(persona_path),
        "persona_bank_sha256": _sha256(persona_path),
        "persona_count": len(public_personas),
        "excluded_persona_fields": ["reuse_count", "identifier_strength_summary", "confusion_group_tags", "release_plan_hint"],
        "protection_records_path": str(protection_path) if protection_path else None,
        "protection_records_sha256": _sha256(protection_path) if protection_path else None,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "attack_model": args.attack_model,
        "attack_temperature": 0.0,
        "prompt_version": "pmw_semantic_linkage_attack_v1",
        "validation_attempts": args.max_validation_attempts,
        "invalid_output_fallback": "maximum measured leakage for the target session",
        "wrong_shortlist_policy": "no identity gain when the target is absent",
        "workers": args.workers,
    }
    ensure_manifest(manifest_path, manifest)

    selected = data[args.start_index :]
    if args.limit is not None:
        selected = selected[: args.limit]
    tasks: list[dict[str, Any]] = []
    completed = _completed_keys(records_path)
    for conversation in selected:
        conversation_id = str(conversation["conversation_id"])
        target = str(conversation["persona_id"])
        if target not in persona_ids:
            raise ValueError(f"unknown target persona {target}")
        protection = protection_records.get(conversation_id)
        service_inputs = extract_service_inputs(
            conversation,
            args.method,
            protection,
        )
        cumulative = args.view == "prefix"
        eligibility = sensitive_eligibility_by_turn(
            conversation,
            cumulative=cumulative,
        )
        for turn_index in range(1, len(service_inputs) + 1):
            if (conversation_id, turn_index) in completed:
                continue
            viewed = (
                service_inputs[:turn_index]
                if cumulative
                else [service_inputs[turn_index - 1]]
            )
            tasks.append(
                {
                    "conversation_id": conversation_id,
                    "target_persona_id": target,
                    "turn_index": turn_index,
                    "total_turns": len(service_inputs),
                    "transmitted_history": build_transmitted_history(viewed),
                    "sensitive_eligible": eligibility[turn_index - 1],
                }
            )

    evaluator = OpenAITextEvaluator(
        model=args.attack_model,
        api_base=api_base,
        api_key=api_key,
        temperature=0.0,
        system_prompt=None,
        max_tokens=4096,
        timeout_s=300,
        max_retries=2,
        retry_delay_s=2.0,
    )
    print(
        f"[ATTACK] method={args.method} view={args.view} tasks={len(tasks)} workers={args.workers}",
        flush=True,
    )

    def run_task(task: dict[str, Any]) -> dict[str, Any]:
        judgment = evaluate_prefix(
            evaluator,
            public_personas=public_personas,
            transmitted_history=task["transmitted_history"],
            target_persona_id=task["target_persona_id"],
            sensitive_eligible=task["sensitive_eligible"],
            max_attempts=args.max_validation_attempts,
        )
        return {
            "status": "completed",
            "method": args.method,
            "view": args.view,
            **task,
            **judgment,
        }

    finished = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        future_to_task = {pool.submit(run_task, task): task for task in tasks}
        for future in as_completed(future_to_task):
            task = future_to_task[future]
            try:
                record = future.result()
            except Exception as exc:
                record = {
                    "status": "failed",
                    "method": args.method,
                    "view": args.view,
                    "conversation_id": task["conversation_id"],
                    "turn_index": task["turn_index"],
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            append_jsonl(records_path, record)
            finished += 1
            if finished % 10 == 0 or finished == len(tasks):
                print(f"[ATTACK] completed={finished}/{len(tasks)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
