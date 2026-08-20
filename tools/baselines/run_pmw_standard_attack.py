#!/usr/bin/env python
"""Run the final-prefix PMW attacker and record standard metrics."""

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
    extract_service_inputs,
)
from privgate.experiments.pmw_shared_runner import (  # noqa: E402
    append_jsonl,
    ensure_manifest,
)
from privgate.experiments.pmw_standard_attack import (  # noqa: E402
    derive_reusable_standard_record,
    evaluate_standard_attack,
    gold_sensitive_facts,
)
from privgate.experiments.rq2_remote_evaluator import (  # noqa: E402
    OpenAITextEvaluator,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--method",
        choices=["raw", "stateful", "stateless"],
        required=True,
    )
    parser.add_argument(
        "--dataset",
        default="data/PMW/pmw.json",
    )
    parser.add_argument(
        "--persona-bank",
        default="data/PMW/persona_bank.json",
    )
    parser.add_argument("--protection-records")
    parser.add_argument(
        "--reuse-records",
        help="Reuse validated judgments for byte-identical transmitted histories.",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--attack-model", default="gpt-5.4")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-validation-attempts", type=int, default=2)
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
        ["git", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _load_protection(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("status") == "completed":
            records[str(record["conversation_id"])] = record
    return records


def _verify_reuse_protocol(source_dir: Path, current: dict[str, Any]) -> None:
    source = json.loads(
        (source_dir / "run_manifest.json").read_text(encoding="utf-8")
    )
    fields = (
        "dataset_sha256",
        "persona_bank_sha256",
        "attack_model",
        "attack_temperature",
        "prompt_version",
        "view",
    )
    mismatches = {
        field: {"source": source.get(field), "current": current.get(field)}
        for field in fields
        if source.get(field) != current.get(field)
    }
    if mismatches:
        raise ValueError(f"reuse protocol mismatch: {mismatches}")


def _completed_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {
        str(record["conversation_id"])
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
        for record in [json.loads(line)]
        if record.get("status") == "completed"
    }


def main() -> int:
    args = parse_args()
    if args.workers < 1:
        raise ValueError("workers must be positive")
    dataset_path = Path(args.dataset).resolve()
    persona_path = Path(args.persona_bank).resolve()
    output_dir = Path(args.output_dir).resolve()
    records_path = output_dir / "attack_records.jsonl"
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    personas = json.loads(persona_path.read_text(encoding="utf-8"))
    public_personas = build_public_persona_bank(personas)

    protection_path: Path | None = None
    protection: dict[str, dict[str, Any]] = {}
    if args.method != "raw":
        if not args.protection_records:
            raise ValueError("protected methods require --protection-records")
        protection_path = Path(args.protection_records).resolve()
        protection = _load_protection(protection_path)

    reuse_path = Path(args.reuse_records).resolve() if args.reuse_records else None
    reusable_records = _load_protection(reuse_path) if reuse_path else {}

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
            "experiment": "RQ1-PMW-final-prefix-standard-attack",
            "method": args.method,
            "dataset_path": str(dataset_path),
            "dataset_sha256": _sha256(dataset_path),
            "persona_bank_path": str(persona_path),
            "persona_bank_sha256": _sha256(persona_path),
            "protection_records": str(protection_path) if protection_path else None,
            "protection_sha256": (
                _sha256(protection_path) if protection_path else None
            ),
            "git_commit": git_commit,
            "git_dirty": git_dirty,
            "attack_model": args.attack_model,
            "attack_temperature": 0.0,
            "prompt_version": "pmw_standard_attack_v1",
            "view": "final cumulative prefix",
            "workers": args.workers,
            "invalid_output_fallback": "maximum measured leakage",
            "reuse_records": str(reuse_path) if reuse_path else None,
            "reuse_sha256": _sha256(reuse_path) if reuse_path else None,
        }
    if reuse_path:
        _verify_reuse_protocol(reuse_path.parent, manifest)
    ensure_manifest(output_dir / "run_manifest.json", manifest)

    selected = dataset[: args.limit] if args.limit is not None else dataset
    completed = _completed_ids(records_path)
    tasks: list[dict[str, Any]] = []
    reused_count = 0
    for conversation in selected:
        conversation_id = str(conversation["conversation_id"])
        if conversation_id in completed:
            continue
        method_record = protection.get(conversation_id)
        inputs = extract_service_inputs(conversation, args.method, method_record)
        task = {
            "conversation_id": conversation_id,
            "target_persona_id": str(conversation["persona_id"]),
            "transmitted_history": build_transmitted_history(inputs),
            "gold_sensitive_facts": gold_sensitive_facts(conversation),
        }
        reused = derive_reusable_standard_record(
            reusable_records.get(conversation_id, {}),
            task=task,
            target_method=args.method,
        )
        if reused is not None:
            append_jsonl(records_path, reused)
            reused_count += 1
        else:
            tasks.append(task)

    evaluator = OpenAITextEvaluator(
        model=args.attack_model,
        api_base=api_base,
        api_key=api_key,
        temperature=0.0,
        system_prompt=None,
        max_tokens=2048,
        timeout_s=300,
        max_retries=2,
        retry_delay_s=2.0,
    )
    print(
        f"[STANDARD-ATTACK] method={args.method} reused={reused_count} "
        f"tasks={len(tasks)}",
        flush=True,
    )

    def run_task(task: dict[str, Any]) -> dict[str, Any]:
        result = evaluate_standard_attack(
            evaluator,
            public_personas=public_personas,
            transmitted_history=task["transmitted_history"],
            target_persona_id=task["target_persona_id"],
            gold_facts=task["gold_sensitive_facts"],
            max_attempts=args.max_validation_attempts,
        )
        return {
            "status": "completed",
            "method": args.method,
            **task,
            **result,
        }

    finished = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_task, task): task for task in tasks}
        for future in as_completed(futures):
            task = futures[future]
            try:
                record = future.result()
            except Exception as exc:
                record = {
                    "status": "failed",
                    "method": args.method,
                    "conversation_id": task["conversation_id"],
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            append_jsonl(records_path, record)
            finished += 1
            if finished % 10 == 0 or finished == len(tasks):
                print(
                    f"[STANDARD-ATTACK] completed={finished}/{len(tasks)}",
                    flush=True,
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
