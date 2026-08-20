#!/usr/bin/env python
"""Generate unified RQ2 MedQA utility and task-role retention results."""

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

from privgate.experiments.rq2_results import (  # noqa: E402
    summarize_medqa,
    summarize_role_retention,
)

METHODS = ["raw", "cprivacy", "papillon", "privgate"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--baseline-audit", default="runs/formal-rq2/baseline_audit.json"
    )
    parser.add_argument(
        "--current-medqa",
        default="runs/formal-rq2/current-privgate-medqa/records.jsonl",
    )
    parser.add_argument(
        "--current-pupa",
        default="runs/formal-rq2/current-privgate-pupa/records.jsonl",
    )
    parser.add_argument(
        "--pupa-judge-summary",
        default="runs/formal-rq2/pupa-judge/summary.json",
    )
    parser.add_argument("--pupa-cprivacy-records")
    parser.add_argument("--output-dir", default="runs/formal-rq2/summary")
    parser.add_argument("--seed", type=int, default=20260851)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_completed(path: Path, count: int) -> dict[int, dict[str, Any]]:
    records: dict[int, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("status") == "completed" and isinstance(
            record.get("sample_index"), int
        ):
            records[record["sample_index"]] = record
    if set(records) != set(range(count)):
        raise ValueError(f"incomplete current output {path}: {len(records)}/{count}")
    return records


def _medqa_inputs(
    baseline_dir: Path,
    current: dict[int, dict[str, Any]],
) -> tuple[dict[str, dict[int, dict[str, Any]]], list[dict[str, Any]]]:
    outcomes: dict[str, dict[int, dict[str, Any]]] = {
        method: {} for method in METHODS
    }
    retention_samples: list[dict[str, Any]] = []
    for index in range(100):
        old = json.loads(
            (baseline_dir / f"compare_{index}.json").read_text(encoding="utf-8")
        )
        now = current[index]
        raw = old["raw_answer"]
        cp = old["results"]["contextual_privacy"]["answer"]
        pap = old["results"]["papillon"]["answer"]
        outcomes["raw"][index] = {
            "correct": int(raw.get("correct") or 0),
            "answered": bool(str(raw.get("raw_response") or "").strip()),
        }
        outcomes["cprivacy"][index] = {
            "correct": int(cp.get("correct") or 0),
            "answered": bool(cp.get("answered")),
        }
        outcomes["papillon"][index] = {
            "correct": int(pap.get("correct") or 0),
            "answered": bool(pap.get("answered")),
        }
        outcomes["privgate"][index] = {
            "correct": int(now["downstream"].get("correct") or 0),
            "answered": bool(now["downstream"].get("answered")),
        }
        if now["qa"]["question"] != old["sample"]["qa"]["question"]:
            raise ValueError(f"MedQA question mismatch at index {index}")
        retention_samples.append(
            {
                "analysis_failure": now["privgate"]["failure_kind"]
                == "analysis_failure",
                "atomic_items": now["privgate"]["atomic_items"],
                "texts_by_method": {
                    "raw": now["qa"]["question"],
                    "cprivacy": old["results"]["contextual_privacy"].get(
                        "sanitized_question", ""
                    ),
                    "papillon": old["results"]["papillon"].get(
                        "sanitized_question", ""
                    ),
                    "privgate": now["privgate"].get("service_input", ""),
                },
            }
        )
    return outcomes, retention_samples


def _pupa_retention_inputs(
    baseline_dir: Path,
    current: dict[int, dict[str, Any]],
    cprivacy_rerun: dict[int, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for index in range(237):
        old = json.loads(
            (baseline_dir / f"result_{index}.json").read_text(encoding="utf-8")
        )
        now = current[index]
        if now["original_query"] != old["sample"]["original_query"]:
            raise ValueError(f"PUPA query mismatch at index {index}")
        if (
            cprivacy_rerun is not None
            and cprivacy_rerun[index]["original_query"] != now["original_query"]
        ):
            raise ValueError(f"rerun CPrivacy query mismatch at index {index}")
        cprivacy_text = (
            cprivacy_rerun[index]["cprivacy"].get("sanitized_query", "")
            if cprivacy_rerun is not None
            else old["results"]["contextual_privacy"].get("sanitized_query", "")
        )
        samples.append(
            {
                "analysis_failure": now["privgate"]["failure_kind"]
                == "analysis_failure",
                "atomic_items": now["privgate"]["atomic_items"],
                "texts_by_method": {
                    "raw": now["original_query"],
                    "cprivacy": cprivacy_text,
                    "papillon": old["results"]["papillon"].get(
                        "sanitized_query", ""
                    ),
                    "privgate": now["privgate"].get("service_input", ""),
                },
            }
        )
    return samples


def main() -> int:
    args = parse_args()
    audit_path = Path(args.baseline_audit).resolve()
    medqa_path = Path(args.current_medqa).resolve()
    pupa_path = Path(args.current_pupa).resolve()
    judge_path = Path(args.pupa_judge_summary).resolve()
    cprivacy_path = (
        Path(args.pupa_cprivacy_records).resolve()
        if args.pupa_cprivacy_records
        else None
    )
    required = (audit_path, medqa_path, pupa_path, judge_path) + (
        (cprivacy_path,) if cprivacy_path else ()
    )
    if any(not path.is_file() for path in required):
        raise FileNotFoundError("one or more complete RQ2 inputs are missing")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if not audit.get("all_reusable"):
        raise RuntimeError("baseline audit did not approve reuse")
    medqa_baseline_dir = Path(audit["medqa"]["artifact_dir"]).resolve()
    pupa_baseline_dir = Path(audit["pupa"]["artifact_dir"]).resolve()
    current_medqa = _load_completed(medqa_path, 100)
    current_pupa = _load_completed(pupa_path, 237)
    cprivacy_rerun = _load_completed(cprivacy_path, 237) if cprivacy_path else None

    medqa_inputs, medqa_retention = _medqa_inputs(
        medqa_baseline_dir, current_medqa
    )
    medqa_summary = summarize_medqa(
        medqa_inputs,
        expected_indices=list(range(100)),
        seed=args.seed,
        bootstrap_samples=args.bootstrap_samples,
    )
    retention = {
        "MedQA": summarize_role_retention(medqa_retention, methods=METHODS),
        "PUPA": summarize_role_retention(
            _pupa_retention_inputs(
                pupa_baseline_dir,
                current_pupa,
                cprivacy_rerun,
            ),
            methods=METHODS,
        ),
    }
    payload = {
        "experiment": "RQ2-unified-summary",
        "input_sha256": {str(path): _sha256(path) for path in required},
        "medqa": medqa_summary,
        "pupa": json.loads(judge_path.read_text(encoding="utf-8")),
        "role_retention": retention,
        "related_targeted_evidence": {
            "valid_tasks": 53,
            "pupa_open_ended": {"win": 16, "loss": 3, "tie": 1},
            "all_tasks": {"win": 22, "loss": 4, "tie": 27},
            "additional_raw_related_values": 269,
            "source": "frozen targeted experiment; not rerun",
        },
    }
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[RQ2-SUMMARY] wrote {output_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
