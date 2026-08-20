#!/usr/bin/env python
"""Answer the frozen PUPA queries produced by the CPrivacy rerun."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from privgate.experiments.pmw_shared_runner import append_jsonl, ensure_manifest  # noqa: E402
from privgate.experiments.rq2_remote_evaluator import OpenAITextEvaluator  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--protection-records",
        default="runs/rq2/pupa/cprivacy/records.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        default="runs/rq2/pupa/cprivacy-downstream",
    )
    parser.add_argument("--env-file", required=True)
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--sample-count", type=int, default=237)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def load_records(path: Path) -> dict[int, dict[str, Any]]:
    records: dict[int, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("status") == "completed":
            records[int(record["sample_index"])] = record
    return records


def completed_indices(path: Path) -> set[int]:
    return set(load_records(path)) if path.exists() else set()


def main() -> int:
    args = parse_args()
    if args.workers < 1:
        raise ValueError("workers must be positive")
    source_path = Path(args.protection_records).resolve()
    output_dir = Path(args.output_dir).resolve()
    source = load_records(source_path)
    expected = set(range(args.sample_count))
    if set(source) != expected:
        raise ValueError(
            f"CPrivacy protection output is incomplete: "
            f"{len(source)}/{args.sample_count}"
        )

    load_dotenv(Path(args.env_file).resolve(), override=True)
    api_base = os.getenv("OPENAI_BASE_URL") or ""
    api_key = os.getenv("OPENAI_API_KEY") or ""
    if not api_base or not api_key:
        raise RuntimeError("downstream API configuration is incomplete")

    output_dir.mkdir(parents=True, exist_ok=True)
    records_path = output_dir / "records.jsonl"
    manifest = {
        "experiment": "RQ2-PUPA-CPrivacy-rerun-v2-downstream",
        "protection_records_path": str(source_path),
        "protection_records_sha256": sha256(source_path),
        "sample_count": args.sample_count,
        "model": args.model,
        "temperature": 0.7,
        "api_host": urlsplit(api_base).hostname,
        "workers": args.workers,
        "empty_protected_input_policy": "skip and count as unanswered",
    }
    ensure_manifest(output_dir / "run_manifest.json", manifest)
    pending = sorted(expected - completed_indices(records_path))
    print(
        f"[CP-DOWNSTREAM] pending={len(pending)}/{args.sample_count}",
        flush=True,
    )
    evaluator = OpenAITextEvaluator(
        model=args.model,
        api_base=api_base,
        api_key=api_key,
        temperature=0.7,
        system_prompt=None,
        max_tokens=4096,
        timeout_s=300,
        max_retries=2,
        retry_delay_s=2.0,
    )

    def run(index: int) -> dict[str, Any]:
        protected = str(source[index]["cprivacy"].get("sanitized_query") or "")
        if not protected:
            downstream = {
                "answer": "",
                "skipped": True,
                "skip_reason": source[index]["cprivacy"].get("failure_kind"),
            }
        else:
            downstream = evaluator.complete(protected)
            downstream.pop("raw_response", None)
        return {
            "status": "completed",
            "sample_index": index,
            "original_query": source[index]["original_query"],
            "sanitized_query": protected,
            "downstream": downstream,
        }

    finished = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        future_to_index = {pool.submit(run, index): index for index in pending}
        for future in as_completed(future_to_index):
            index = future_to_index[future]
            try:
                record = future.result()
            except Exception as exc:
                record = {
                    "status": "failed",
                    "sample_index": index,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            append_jsonl(records_path, record)
            finished += 1
            if finished % 10 == 0 or finished == len(pending):
                print(f"[CP-DOWNSTREAM] completed={finished}/{len(pending)}", flush=True)

    completed = load_records(records_path)
    if set(completed) == expected:
        answered = sum(bool(completed[i]["downstream"].get("answer")) for i in expected)
        summary = {
            "sample_count": args.sample_count,
            "answered": answered,
            "unanswered": args.sample_count - answered,
            "records_sha256": sha256(records_path),
        }
        (output_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(
            f"[CP-DOWNSTREAM] answered={answered}/{args.sample_count}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
