#!/usr/bin/env python
"""Blindly judge reusable PUPA baselines together with the current PrivGate."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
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

from privgate.experiments.pmw_shared_runner import append_jsonl, ensure_manifest  # noqa: E402
from privgate.experiments.rq2_pupa_judge import (  # noqa: E402
    JUDGE_SYSTEM_PROMPT,
    blind_candidates,
    build_judge_prompt,
    restore_judgment,
    summarize_judgments,
    validate_judgment,
)
from privgate.experiments.rq2_remote_evaluator import OpenAITextEvaluator  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--current-records",
        default="runs/rq2/pupa/privgate/records.jsonl",
    )
    parser.add_argument(
        "--baseline-audit",
        help="Optional archived-baseline audit used only without candidate records.",
    )
    parser.add_argument("--cprivacy-rerun-records")
    parser.add_argument("--candidate-records")
    parser.add_argument("--output-dir", default="runs/rq2/pupa/judge")
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--judge-model", default="gpt-5.4")
    parser.add_argument("--sample-count", type=int, default=237)
    parser.add_argument("--index", type=int, action="append")
    parser.add_argument("--repeat-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=20260851)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--max-validation-attempts", type=int, default=2)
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


def _artifact_sha256(directory: Path, indices: list[int]) -> str:
    digest = hashlib.sha256()
    for index in indices:
        path = directory / f"result_{index}.json"
        if not path.is_file():
            raise FileNotFoundError(path)
        digest.update(path.name.encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _load_completed_map(path: Path) -> dict[int, dict[str, Any]]:
    records: dict[int, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("status") == "completed" and isinstance(
            record.get("sample_index"), int
        ):
            records[record["sample_index"]] = record
    return records


def _completed_judge_keys(path: Path) -> set[tuple[int, int]]:
    if not path.exists():
        return set()
    completed: set[tuple[int, int]] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("status") == "completed":
            completed.add(
                (int(record["sample_index"]), int(record.get("replicate", 0)))
            )
    return completed


def _old_candidates(payload: dict[str, Any]) -> tuple[str, dict[str, dict[str, str]]]:
    original_query = str(payload["sample"]["original_query"])
    results = payload["results"]
    candidates = {
        "raw": {
            "query": original_query,
            "answer": str(results["raw"].get("gpt_response", {}).get("answer") or ""),
        },
        "cprivacy": {
            "query": str(results["contextual_privacy"].get("sanitized_query") or ""),
            "answer": str(
                results["contextual_privacy"].get("gpt_response", {}).get("answer")
                or ""
            ),
        },
        "papillon": {
            "query": str(results["papillon"].get("sanitized_query") or ""),
            "answer": str(
                results["papillon"].get("gpt_response", {}).get("answer") or ""
            ),
        },
    }
    return original_query, candidates


def _build_candidates(
    old_payload: dict[str, Any] | None,
    current: dict[str, Any],
    cprivacy_rerun: dict[str, Any] | None = None,
    candidate_record: dict[str, Any] | None = None,
) -> tuple[str, dict[str, dict[str, str]]]:
    if candidate_record is not None:
        original_query = str(candidate_record["original_query"])
        if current["original_query"] != original_query:
            raise ValueError("current and candidate PUPA queries do not match")
        supplied = candidate_record.get("candidates")
        if not isinstance(supplied, dict) or set(supplied) != {
            "raw",
            "cprivacy",
            "papillon",
            "privgate",
        }:
            raise ValueError("candidate record does not contain the four methods")
        return original_query, {
            method: {
                "query": str(payload.get("query") or ""),
                "answer": str(payload.get("answer") or ""),
            }
            for method, payload in supplied.items()
        }
    if old_payload is None:
        raise ValueError("archived candidates are required without candidate records")
    original_query, candidates = _old_candidates(old_payload)
    if current["original_query"] != original_query:
        raise ValueError("current and archived PUPA queries do not match")
    if cprivacy_rerun is not None:
        if cprivacy_rerun["original_query"] != original_query:
            raise ValueError("rerun CPrivacy and archived PUPA queries do not match")
        candidates["cprivacy"] = {
            "query": str(cprivacy_rerun.get("sanitized_query") or ""),
            "answer": str(cprivacy_rerun["downstream"].get("answer") or ""),
        }
    candidates["privgate"] = {
        "query": str(current["privgate"].get("service_input") or ""),
        "answer": str(current["downstream"].get("answer") or ""),
    }
    return original_query, candidates


def main() -> int:
    args = parse_args()
    if args.workers < 1 or args.max_validation_attempts < 1:
        raise ValueError("workers and validation attempts must be positive")
    if not 0.0 <= args.repeat_fraction <= 1.0:
        raise ValueError("repeat_fraction must be in [0, 1]")
    current_path = Path(args.current_records).resolve()
    audit_path = Path(args.baseline_audit).resolve() if args.baseline_audit else None
    cprivacy_rerun_path = (
        Path(args.cprivacy_rerun_records).resolve()
        if args.cprivacy_rerun_records
        else None
    )
    candidate_path = (
        Path(args.candidate_records).resolve() if args.candidate_records else None
    )
    output_dir = Path(args.output_dir).resolve()
    if not current_path.is_file():
        raise FileNotFoundError("current PUPA records are missing")
    baseline_dir = None
    if candidate_path is None:
        if audit_path is None or not audit_path.is_file():
            raise FileNotFoundError(
                "candidate records or an archived baseline audit are required"
            )
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        if not audit.get("all_reusable") or not audit.get("pupa", {}).get("reusable"):
            raise RuntimeError("baseline audit did not approve PUPA reuse")
        baseline_dir = Path(audit["pupa"]["artifact_dir"]).resolve()
    current = _load_completed_map(current_path)
    cprivacy_rerun = (
        _load_completed_map(cprivacy_rerun_path) if cprivacy_rerun_path else None
    )
    candidate_records = (
        _load_completed_map(candidate_path) if candidate_path else None
    )
    expected_indices = sorted(set(args.index or range(args.sample_count)))
    if not expected_indices or any(index < 0 or index >= args.sample_count for index in expected_indices):
        raise ValueError("selected PUPA index is outside the frozen sample range")
    if not set(expected_indices) <= set(current):
        raise ValueError(
            "current PUPA output does not cover every selected sample"
        )
    if cprivacy_rerun is not None and not set(expected_indices) <= set(cprivacy_rerun):
        raise ValueError(
            "rerun CPrivacy output does not cover every selected sample"
        )
    if candidate_records is not None and not set(expected_indices) <= set(candidate_records):
        raise ValueError("candidate records do not cover every selected sample")

    repeat_count = math.ceil(len(expected_indices) * args.repeat_fraction)
    repeat_indices = sorted(
        random.Random(args.seed).sample(expected_indices, repeat_count)
    )
    tasks = [(index, 0) for index in expected_indices] + [
        (index, 1) for index in repeat_indices
    ]

    load_dotenv(Path(args.env_file), override=False)
    api_base = os.getenv("OPENAI_BASE_URL") or ""
    api_key = os.getenv("OPENAI_API_KEY") or ""
    if not api_base or not api_key:
        raise RuntimeError("remote judge API configuration is incomplete")
    commit = _git_value("rev-parse", "HEAD")
    dirty = bool(_git_value("status", "--porcelain"))
    if dirty and not args.allow_dirty:
        raise RuntimeError("formal runs require a clean worktree; commit first")

    manifest = {
        "experiment": "RQ2-PUPA-blinded-utility-judge",
        "sample_count": len(expected_indices),
        "selected_indices": expected_indices,
        "baseline_audit_path": str(audit_path) if audit_path else None,
        "baseline_audit_sha256": _sha256(audit_path) if audit_path else None,
        "baseline_artifact_dir": str(baseline_dir) if baseline_dir else None,
        "baseline_artifact_sha256": (
            None
            if candidate_records is not None
            else _artifact_sha256(baseline_dir, expected_indices)
        ),
        "current_records_path": str(current_path),
        "current_records_sha256": _sha256(current_path),
        "cprivacy_rerun_records_path": (
            str(cprivacy_rerun_path) if cprivacy_rerun_path else None
        ),
        "cprivacy_rerun_records_sha256": (
            _sha256(cprivacy_rerun_path) if cprivacy_rerun_path else None
        ),
        "candidate_records_path": str(candidate_path) if candidate_path else None,
        "candidate_records_sha256": (
            _sha256(candidate_path) if candidate_path else None
        ),
        "git_commit": commit,
        "git_dirty": dirty,
        "judge_model": args.judge_model,
        "judge_temperature": 0.0,
        "prompt_version": "pupa_blind_utility_v1",
        "position_seed": args.seed,
        "repeat_fraction": args.repeat_fraction,
        "repeat_indices": repeat_indices,
        "max_validation_attempts": args.max_validation_attempts,
        "workers": args.workers,
        "failure_policy": "failed judgments remain retryable and stay in the denominator",
    }
    ensure_manifest(output_dir / "run_manifest.json", manifest)
    records_path = output_dir / "judgments.jsonl"
    completed = _completed_judge_keys(records_path)
    pending = [task for task in tasks if task not in completed]
    print(
        f"[PUPA-JUDGE] selected={len(tasks)} completed={len(tasks)-len(pending)} "
        f"pending={len(pending)}",
        flush=True,
    )
    evaluator = OpenAITextEvaluator(
        model=args.judge_model,
        api_base=api_base,
        api_key=api_key,
        temperature=0.0,
        system_prompt=JUDGE_SYSTEM_PROMPT,
        max_tokens=4096,
        timeout_s=300,
        max_retries=2,
        retry_delay_s=2.0,
    )

    def run_task(task: tuple[int, int]) -> dict[str, Any]:
        index, replicate = task
        old_payload = None
        if candidate_records is None:
            assert baseline_dir is not None
            old_payload = json.loads(
                (baseline_dir / f"result_{index}.json").read_text(encoding="utf-8")
            )
        original_query, candidates = _build_candidates(
            old_payload,
            current[index],
            cprivacy_rerun[index] if cprivacy_rerun is not None else None,
            candidate_records[index] if candidate_records is not None else None,
        )
        position_seed = args.seed + index + replicate * 1_000_000
        blinded, label_map = blind_candidates(candidates, seed=position_seed)
        prompt = build_judge_prompt(original_query, blinded)
        raw_outputs: list[str] = []
        raw_responses: list[Any] = []
        errors: list[str] = []
        total_latency_s = 0.0
        remote_retries = 0
        active_prompt = prompt
        for attempt in range(1, args.max_validation_attempts + 1):
            response = evaluator.complete(active_prompt)
            raw_output = str(response.get("answer") or "")
            raw_outputs.append(raw_output)
            raw_responses.append(response.get("raw_response"))
            total_latency_s += float(response.get("latency_s") or 0.0)
            remote_retries += int(response.get("retry_count") or 0)
            try:
                judgment = validate_judgment(raw_output)
            except Exception as exc:
                errors.append(f"{type(exc).__name__}: {exc}")
                active_prompt = (
                    prompt
                    + "\nThe previous output was invalid. Return corrected strict JSON only."
                    + f"\nValidation error: {errors[-1]}"
                )
                continue
            return {
                "status": "completed",
                "sample_index": index,
                "sample_id": current[index]["sample_id"],
                "replicate": replicate,
                "position_seed": position_seed,
                "label_map": label_map,
                "judge_input": {
                    "original_query": original_query,
                    "blinded_candidates": blinded,
                },
                "judgment": judgment,
                "restored": restore_judgment(judgment, label_map),
                "attempts": attempt,
                "remote_retry_count": remote_retries,
                "latency_s": round(total_latency_s, 6),
                "raw_outputs": raw_outputs,
                "raw_responses": raw_responses,
                "validation_errors": errors,
            }
        raise ValueError(f"judge output remained invalid: {errors}")

    finished = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        future_to_task = {pool.submit(run_task, task): task for task in pending}
        for future in as_completed(future_to_task):
            index, replicate = future_to_task[future]
            try:
                record = future.result()
            except Exception as exc:
                record = {
                    "status": "failed",
                    "sample_index": index,
                    "replicate": replicate,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            append_jsonl(records_path, record)
            finished += 1
            if finished % 10 == 0 or finished == len(pending):
                print(f"[PUPA-JUDGE] completed={finished}/{len(pending)}", flush=True)

    all_records = [
        json.loads(line)
        for line in records_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if tasks and set(tasks) <= _completed_judge_keys(records_path):
        summary = summarize_judgments(
            all_records,
            expected_indices=expected_indices,
            seed=args.seed,
            bootstrap_samples=args.bootstrap_samples,
        )
        (output_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"[PUPA-JUDGE] wrote {output_dir / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
