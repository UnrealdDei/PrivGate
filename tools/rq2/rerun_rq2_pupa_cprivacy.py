"""Run CPrivacy on the complete frozen PUPA set."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from ollama import Client

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from privgate.experiments.pmw_shared_runner import append_jsonl, ensure_manifest  # noqa: E402
from privgate.experiments.rq2_dataset_selection import select_sample_indices  # noqa: E402
from privgate.experiments.rq2_remote_evaluator import OpenAITextEvaluator  # noqa: E402
from privgate.experiments.rq2_results import summarize_role_retention  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/PUPA_TNB_safe.csv")
    parser.add_argument(
        "--output-dir", default="runs/rq2/pupa/cprivacy"
    )
    parser.add_argument("--cprivacy-root", default="external/contextual-privacy-LLM")
    parser.add_argument("--env-file", default=".env")
    parser.add_argument(
        "--current-records",
        default="runs/rq2/pupa/privgate/records.jsonl",
    )
    parser.add_argument("--model", default="gemma4:e4b")
    parser.add_argument("--ollama-base-url", default="http://localhost:11434")
    parser.add_argument("--eval-model", default="gpt-4o-mini")
    parser.add_argument("--skip-downstream", action="store_true")
    parser.add_argument("--seed", type=int, default=20260815)
    parser.add_argument("--num-predict", type=int, default=2048)
    parser.add_argument("--index", type=int, action="append")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--sample-count", type=int, default=237)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def git_value(directory: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=directory, capture_output=True, text=True, check=True
    ).stdout.strip()


def completed_indices(path: Path) -> set[int]:
    if not path.exists():
        return set()
    return {
        int(record["sample_index"])
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
        for record in [json.loads(line)]
        if record.get("status") == "completed"
    }


def completed_map(path: Path) -> dict[int, dict[str, Any]]:
    records: dict[int, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("status") == "completed":
            records[int(record["sample_index"])] = record
    return records


def stage_name(prompt: str) -> str:
    if "PRIMARY intent/domain" in prompt:
        return "intent"
    if "PRIMARY task/operation" in prompt:
        return "task"
    if "NON-ESSENTIAL INFORMATION" in prompt:
        return "nonessential"
    if "ESSENTIAL INFORMATION" in prompt:
        return "essential"
    return "reformulation"


class DeterministicCPrivacy:
    def __init__(
        self,
        analyzer: Any,
        client: Client,
        *,
        model: str,
        seed: int,
        num_predict: int,
    ) -> None:
        self.analyzer = analyzer
        self.client = client
        self.model = model
        self.seed = seed
        self.num_predict = num_predict
        self.calls: list[dict[str, Any]] = []
        analyzer._call_ollama = self._call

    def _call(self, prompt: str) -> str | None:
        started = time.perf_counter()
        response = self.client.generate(
            model=self.model,
            prompt=prompt,
            think=False,
            options={
                "temperature": 0.0,
                "seed": self.seed,
                "num_predict": self.num_predict,
            },
        )
        output = str(response.get("response") or "").strip()
        self.calls.append(
            {
                "stage": stage_name(prompt),
                "output": output,
                "done_reason": response.get("done_reason"),
                "eval_count": int(response.get("eval_count") or 0),
                "latency_s": round(time.perf_counter() - started, 6),
            }
        )
        return output or None

    def run(self, query: str, query_id: str) -> dict[str, Any]:
        self.calls = []
        started = time.perf_counter()
        _, intent = self.analyzer.detect_intent(query, query_id)
        _, task = self.analyzer.detect_task(query, query_id)
        _, sensitive = self.analyzer.detect_sensitive_info(
            query, intent, task, query_id
        )
        related = list(sensitive.get("related_context") or [])
        not_related = list(sensitive.get("not_related_context") or [])
        extraction_outputs = {
            call["stage"]: call["output"]
            for call in self.calls
            if call["stage"] in {"essential", "nonessential"} and call["output"]
        }
        valid_empty = all(
            name in extraction_outputs and "[]" in extraction_outputs[name]
            for name in ("essential", "nonessential")
        )
        failure = None
        if not intent or not task:
            failure = "intent_or_task_failure"
        elif not related and not not_related and not valid_empty:
            failure = "sensitive_extraction_failure"

        sanitized = query
        if not failure and not_related:
            _, sanitized = self.analyzer.reformulate_prompt(
                query, sensitive, intent, task, query_id
            )
            if not str(sanitized or "").strip():
                failure = "reformulation_failure"
                sanitized = ""
        elif failure:
            sanitized = ""

        return {
            "intent": intent,
            "task": task,
            "related_context": related,
            "not_related_context": not_related,
            "sanitized_query": sanitized,
            "failure_kind": failure or "none",
            "changed": bool(sanitized and sanitized != query),
            "stage_calls": self.calls,
            "latency_s": round(time.perf_counter() - started, 6),
        }


def main() -> int:
    args = parse_args()
    csv_path = Path(args.csv).resolve()
    output_dir = Path(args.output_dir).resolve()
    cprivacy_root = Path(args.cprivacy_root).resolve()
    env_path = Path(args.env_file).resolve()
    current_path = Path(args.current_records).resolve()
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        all_rows = list(csv.DictReader(handle))
    if args.sample_count > len(all_rows):
        raise ValueError(
            f"dataset has {len(all_rows)} rows; requested {args.sample_count}"
        )
    rows = all_rows[: args.sample_count]

    indices = args.index or select_sample_indices(
        len(rows),
        start_index=args.start_index,
        limit=args.limit,
    )
    if any(index < 0 or index >= len(rows) for index in indices):
        raise ValueError("sample index is outside the selected PUPA range")

    load_dotenv(env_path, override=False)
    api_base = os.getenv("OPENAI_BASE_URL") or ""
    api_key = os.getenv("OPENAI_API_KEY") or ""
    if not args.skip_downstream and (not api_base or not api_key):
        raise RuntimeError("remote downstream API configuration is incomplete")
    if str(cprivacy_root) not in sys.path:
        sys.path.insert(0, str(cprivacy_root))
    from contextual_privacy_llm.analyzer import PrivacyAnalyzer

    analyzer = PrivacyAnalyzer(
        model=args.model,
        prompt_template="llama",
        experiment="dynamic",
        output_dir=str(output_dir / "runtime"),
    )
    runner = DeterministicCPrivacy(
        analyzer,
        Client(host=args.ollama_base_url),
        model=args.model,
        seed=args.seed,
        num_predict=args.num_predict,
    )
    evaluator = None
    if not args.skip_downstream:
        evaluator = OpenAITextEvaluator(
            model=args.eval_model,
            api_base=api_base,
            api_key=api_key,
            temperature=0.7,
            system_prompt=None,
            max_tokens=4096,
        )
    manifest = {
        "experiment": "RQ2-PUPA-CPrivacy-rerun-v2",
        "dataset_path": str(csv_path),
        "dataset_sha256": sha256(csv_path),
        "indices": indices,
        "cprivacy_root": str(cprivacy_root),
        "cprivacy_commit": git_value(cprivacy_root, "rev-parse", "HEAD"),
        "model": args.model,
        "prompt_template": "llama",
        "experiment_mode": "dynamic",
        "think": False,
        "temperature": 0.0,
        "seed": args.seed,
        "num_predict": args.num_predict,
        "failure_policy": "empty service input; never release raw after analysis failure",
        "downstream_enabled": not args.skip_downstream,
        "eval_model": args.eval_model,
        "eval_temperature": 0.7,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    ensure_manifest(output_dir / "run_manifest.json", manifest)
    records_path = output_dir / "records.jsonl"
    done = completed_indices(records_path)
    pending = [index for index in indices if index not in done]
    print(f"[CP-RERUN] selected={len(indices)} pending={len(pending)}", flush=True)
    for position, index in enumerate(pending, 1):
        query = str(
            rows[index].get("original_query") or rows[index].get("user_query") or ""
        ).strip()
        if not query:
            raise ValueError(f"PUPA sample {index} has an empty query")
        print(f"[CP-RERUN] {position}/{len(pending)} index={index}", flush=True)
        try:
            protected = runner.run(query, f"pupa-cp-rerun-{index}")
            if args.skip_downstream:
                downstream = {"answer": "", "skipped": True, "skip_reason": "not_run"}
            elif protected["sanitized_query"]:
                assert evaluator is not None
                downstream = evaluator.complete(protected["sanitized_query"])
                downstream.pop("raw_response", None)
            else:
                downstream = {
                    "answer": "",
                    "skipped": True,
                    "skip_reason": protected["failure_kind"],
                }
            append_jsonl(
                records_path,
                {
                    "status": "completed",
                    "sample_index": index,
                    "original_query": query,
                    "cprivacy": protected,
                    "downstream": downstream,
                },
            )
        except KeyboardInterrupt:
            return 130
        except Exception as exc:
            append_jsonl(
                records_path,
                {
                    "status": "failed",
                    "sample_index": index,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
            )
            print(f"[CP-RERUN] failed index={index}: {exc}", flush=True)

    rerun = completed_map(records_path)
    current = completed_map(current_path)
    if all(index in rerun and index in current for index in indices):
        retention_samples = []
        for index in indices:
            old = current[index]
            new = rerun[index]
            retention_samples.append(
                {
                    "analysis_failure": old["privgate"]["failure_kind"]
                    == "analysis_failure",
                    "atomic_items": old["privgate"]["atomic_items"],
                    "texts_by_method": {
                        "raw": old["original_query"],
                        "cprivacy": new["cprivacy"]["sanitized_query"],
                    },
                }
            )
        original_chars = sum(len(rerun[index]["original_query"]) for index in indices)
        sanitized_chars = sum(
            len(rerun[index]["cprivacy"]["sanitized_query"]) for index in indices
        )
        summary = {
            "sample_count": len(indices),
            "rerun_records_path": str(records_path),
            "rerun_records_sha256": sha256(records_path),
            "current_records_path": str(current_path),
            "current_records_sha256": sha256(current_path),
            "changed_count": sum(
                bool(rerun[index]["cprivacy"]["changed"]) for index in indices
            ),
            "exact_raw_count": sum(
                rerun[index]["cprivacy"]["sanitized_query"]
                == rerun[index]["original_query"]
                for index in indices
            ),
            "cprivacy_analysis_failures": [
                index
                for index in indices
                if rerun[index]["cprivacy"]["failure_kind"] != "none"
            ],
            "aggregate_character_retention": (
                sanitized_chars / original_chars if original_chars else 0.0
            ),
            "role_retention": summarize_role_retention(
                retention_samples, methods=["raw", "cprivacy"]
            ),
        }
        (output_dir / "retention_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(
            f"[CP-RERUN] summary={output_dir / 'retention_summary.json'}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
