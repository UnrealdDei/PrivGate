#!/usr/bin/env python
"""Generate PUPA downstream answers for all four methods with one model."""

from __future__ import annotations

import argparse
import csv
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
from privgate.experiments.rq2_dataset_selection import missing_sample_indices  # noqa: E402
from privgate.experiments.rq2_remote_evaluator import OpenAITextEvaluator  # noqa: E402

METHODS = ("raw", "cprivacy", "papillon", "privgate")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--current-records",
        default="runs/rq2/pupa/privgate/records.jsonl",
    )
    parser.add_argument(
        "--cprivacy-records",
        default="runs/rq2/pupa/cprivacy/records.jsonl",
    )
    parser.add_argument(
        "--papillon-records",
        default="runs/rq2/pupa/papillon/records.jsonl",
    )
    parser.add_argument("--csv", default="data/PUPA_TNB_safe.csv")
    parser.add_argument(
        "--baseline-audit",
        help="Optional archived-baseline audit used only to fill missing Papillon records.",
    )
    parser.add_argument(
        "--output-dir", default="runs/rq2/pupa/downstream"
    )
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--model", default="gpt-5.4")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--sample-count", type=int, default=237)
    parser.add_argument("--index", type=int, action="append")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def load_completed(path: Path) -> dict[int, dict[str, Any]]:
    records: dict[int, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("status") == "completed":
            records[int(record["sample_index"])] = record
    return records


def completed_answer_keys(path: Path) -> set[tuple[int, str]]:
    if not path.exists():
        return set()
    keys: set[tuple[int, str]] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("status") == "completed":
            keys.add((int(record["sample_index"]), str(record["method"])))
    return keys


def main() -> int:
    args = parse_args()
    if args.workers < 1:
        raise ValueError("workers must be positive")
    current_path = Path(args.current_records).resolve()
    cprivacy_path = Path(args.cprivacy_records).resolve()
    papillon_path = (
        Path(args.papillon_records).resolve() if args.papillon_records else None
    )
    csv_path = Path(args.csv).resolve()
    audit_path = Path(args.baseline_audit).resolve() if args.baseline_audit else None
    output_dir = Path(args.output_dir).resolve()
    baseline_dir = None
    if audit_path is not None:
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        if not audit.get("all_reusable") or not audit.get("pupa", {}).get("reusable"):
            raise RuntimeError("baseline audit did not approve PUPA reuse")
        baseline_dir = Path(audit["pupa"]["artifact_dir"]).resolve()
    current = load_completed(current_path)
    cprivacy = load_completed(cprivacy_path)
    papillon = load_completed(papillon_path) if papillon_path else {}
    frozen = set(range(args.sample_count))
    indices = sorted(set(args.index or frozen))
    if not indices or not set(indices) <= frozen:
        raise ValueError("selected PUPA index is outside the selected sample range")
    if missing_sample_indices(indices, set(current)) or missing_sample_indices(
        indices, set(cprivacy)
    ):
        raise ValueError("current PrivGate or rerun CPrivacy records are incomplete")
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        source_rows = list(csv.DictReader(handle))
    if len(source_rows) < args.sample_count:
        raise ValueError("PUPA CSV does not cover the selected sample range")

    inputs: dict[int, dict[str, Any]] = {}
    for index in indices:
        original = str(source_rows[index].get("user_query") or "").strip()
        old_path = baseline_dir / f"result_{index}.json" if baseline_dir else None
        old = (
            json.loads(old_path.read_text(encoding="utf-8"))
            if old_path is not None and old_path.is_file()
            else None
        )
        if current[index]["original_query"] != original:
            raise ValueError(f"PrivGate query mismatch at sample {index}")
        if cprivacy[index]["original_query"] != original:
            raise ValueError(f"CPrivacy query mismatch at sample {index}")
        if index in papillon:
            if papillon[index]["original_query"] != original:
                raise ValueError(f"Papillon query mismatch at sample {index}")
            papillon_query = str(
                papillon[index]["papillon"].get("sanitized_query") or ""
            )
        elif old is not None:
            papillon_query = str(
                old["results"]["papillon"].get("sanitized_query") or ""
            )
        else:
            raise ValueError(f"Papillon output is missing at sample {index}")
        inputs[index] = {
            "sample_id": current[index]["sample_id"],
            "original_query": original,
            "queries": {
                "raw": original,
                "cprivacy": str(
                    cprivacy[index]["cprivacy"].get("sanitized_query") or ""
                ),
                "papillon": papillon_query,
                "privgate": str(
                    current[index]["privgate"].get("service_input") or ""
                ),
            },
        }

    load_dotenv(Path(args.env_file).resolve(), override=True)
    api_base = os.getenv("OPENAI_BASE_URL") or ""
    api_key = os.getenv("OPENAI_API_KEY") or ""
    if not api_base or not api_key:
        raise RuntimeError("downstream API configuration is incomplete")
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

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "experiment": "RQ2-PUPA-all-method-downstream",
        "selected_indices": indices,
        "sample_count": len(indices),
        "methods": list(METHODS),
        "current_records_path": str(current_path),
        "current_records_sha256": sha256(current_path),
        "cprivacy_records_path": str(cprivacy_path),
        "cprivacy_records_sha256": sha256(cprivacy_path),
        "papillon_records_path": str(papillon_path) if papillon_path else None,
        "papillon_records_sha256": sha256(papillon_path) if papillon_path else None,
        "dataset_path": str(csv_path),
        "dataset_sha256": sha256(csv_path),
        "baseline_audit_path": str(audit_path) if audit_path else None,
        "baseline_audit_sha256": sha256(audit_path) if audit_path else None,
        "model": args.model,
        "temperature": 0.7,
        "max_tokens": 4096,
        "api_host": urlsplit(api_base).hostname,
        "workers": args.workers,
        "empty_protected_input_policy": "skip and count as unanswered",
    }
    ensure_manifest(output_dir / "run_manifest.json", manifest)
    answers_path = output_dir / "answers.jsonl"
    completed = completed_answer_keys(answers_path)
    tasks = [
        (index, method)
        for index in indices
        for method in METHODS
        if (index, method) not in completed
    ]
    print(
        f"[PUPA-DOWNSTREAM] pending={len(tasks)}/{len(indices) * len(METHODS)}",
        flush=True,
    )

    def run(task: tuple[int, str]) -> dict[str, Any]:
        index, method = task
        query = inputs[index]["queries"][method]
        if query:
            downstream = evaluator.complete(query)
            downstream.pop("raw_response", None)
        else:
            downstream = {
                "answer": "",
                "skipped": True,
                "skip_reason": "empty protected input",
            }
        return {
            "status": "completed",
            "sample_index": index,
            "method": method,
            "query": query,
            "downstream": downstream,
        }

    finished = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        future_to_task = {pool.submit(run, task): task for task in tasks}
        for future in as_completed(future_to_task):
            index, method = future_to_task[future]
            try:
                record = future.result()
            except Exception as exc:
                record = {
                    "status": "failed",
                    "sample_index": index,
                    "method": method,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            append_jsonl(answers_path, record)
            finished += 1
            if finished % 20 == 0 or finished == len(tasks):
                print(
                    f"[PUPA-DOWNSTREAM] completed={finished}/{len(tasks)}",
                    flush=True,
                )

    answer_map: dict[tuple[int, str], dict[str, Any]] = {}
    for line in answers_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("status") == "completed":
            answer_map[(int(record["sample_index"]), record["method"])] = record
    expected = {(index, method) for index in indices for method in METHODS}
    if set(answer_map) >= expected:
        consolidated = []
        for index in indices:
            candidates = {
                method: {
                    "query": inputs[index]["queries"][method],
                    "answer": str(
                        answer_map[(index, method)]["downstream"].get("answer") or ""
                    ),
                }
                for method in METHODS
            }
            consolidated.append(
                {
                    "status": "completed",
                    "sample_index": index,
                    "sample_id": inputs[index]["sample_id"],
                    "original_query": inputs[index]["original_query"],
                    "candidates": candidates,
                }
            )
        records_path = output_dir / "records.jsonl"
        records_path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in consolidated),
            encoding="utf-8",
        )
        summary = {
            "sample_count": len(indices),
            "records_sha256": sha256(records_path),
            "answered_by_method": {
                method: sum(bool(row["candidates"][method]["answer"]) for row in consolidated)
                for method in METHODS
            },
        }
        (output_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"[PUPA-DOWNSTREAM] wrote {records_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
