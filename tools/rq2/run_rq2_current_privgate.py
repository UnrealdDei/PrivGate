#!/usr/bin/env python
"""Run the frozen current PrivGate on a resumable MedQA or PUPA range."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

from ollama import Client as OllamaSdkClient
ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dotenv import load_dotenv  # noqa: E402

from privgate.clients.ollama_client import OllamaClient  # noqa: E402
from privgate.config import Config  # noqa: E402
from privgate.experiments.pmw_shared_runner import append_jsonl, ensure_manifest  # noqa: E402
from privgate.experiments.rq2_dataset_selection import select_sample_indices  # noqa: E402
from privgate.experiments.rq2_current_runner import (  # noqa: E402
    load_completed_sample_indices,
    run_medqa_sample,
    run_pupa_sample,
)
from privgate.experiments.rq2_remote_evaluator import OpenAITextEvaluator  # noqa: E402
from privgate.pipeline.service import PrivGateService  # noqa: E402
from privgate.stages.risk_assessor import RiskAssessor  # noqa: E402
from privgate.stages.task_interpreter import TaskInterpreter  # noqa: E402
from privgate.stages.utility_slot_assessor import UtilitySlotAssessor  # noqa: E402

RQ2_PROFILE = "P0"
RQ2_TAU_I = 4.5
RQ2_TAU_H = 2.5


MEDQA_SYSTEM_PROMPT = (
    "你是一位考试答题助手。请只输出一个大写字母作为答案（A/B/C/D/E/F），"
    "不要解释，不要输出额外文本。"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["medqa", "pupa"], required=True)
    parser.add_argument("--csv")
    parser.add_argument("--output-dir")
    parser.add_argument(
        "--baseline-audit",
        help="Optional audit file when reusing archived baseline outputs.",
    )
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--model", default="gemma4:e4b")
    parser.add_argument("--seed", type=int, default=20260851)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--sample-count", type=int)
    parser.add_argument("--skip-downstream", action="store_true")
    parser.add_argument("--eval-model")
    parser.add_argument("--eval-api-base")
    parser.add_argument("--eval-api-key")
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


def _ollama_model_record(
    model: str,
    base_url: str,
    *,
    client_factory: Callable[..., Any] = OllamaSdkClient,
) -> str:
    response = client_factory(host=base_url).list()
    for item in response.models:
        if item.model == model:
            return f"{item.model} {item.digest} {item.size}"
    return "not-listed"


def _defaults(dataset: str) -> tuple[Path, Path, int]:
    if dataset == "medqa":
        return (
            ROOT / "data" / "medqa_priv_1-100.csv",
            ROOT / "runs" / "rq2" / "medqa" / "privgate",
            100,
        )
    return (
        ROOT / "data" / "PUPA_TNB_safe.csv",
        ROOT / "runs" / "rq2" / "pupa" / "privgate",
        237,
    )


def main() -> int:
    args = parse_args()
    default_csv, default_output, expected_count = _defaults(args.dataset)
    if args.sample_count is not None:
        expected_count = args.sample_count
    csv_path = Path(args.csv).resolve() if args.csv else default_csv.resolve()
    output_dir = (
        Path(args.output_dir).resolve() if args.output_dir else default_output.resolve()
    )
    records_path = output_dir / "records.jsonl"
    manifest_path = output_dir / "run_manifest.json"
    trace_dir = output_dir / "traces"
    audit_path = Path(args.baseline_audit).resolve() if args.baseline_audit else None
    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)
    if audit_path is not None:
        if not audit_path.is_file():
            raise FileNotFoundError(audit_path)
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        if not audit.get("all_reusable"):
            raise RuntimeError("baseline audit did not approve reuse")

    load_dotenv(Path(args.env_file), override=False)
    eval_model = args.eval_model or os.getenv("EVAL_MODEL") or "gpt-4o-mini"
    eval_api_base = args.eval_api_base or os.getenv("OPENAI_BASE_URL") or ""
    eval_api_key = args.eval_api_key or os.getenv("OPENAI_API_KEY") or ""
    if not args.skip_downstream and (not eval_api_base or not eval_api_key):
        raise RuntimeError("remote evaluation API configuration is incomplete")

    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        all_rows = [dict(row) for row in csv.DictReader(handle)]
    if len(all_rows) < expected_count:
        raise ValueError(f"dataset has {len(all_rows)} rows; expected {expected_count}")
    rows = all_rows[:expected_count]

    git_commit = _git_value("rev-parse", "HEAD")
    git_dirty = bool(_git_value("status", "--porcelain"))
    if git_dirty and not args.allow_dirty:
        raise RuntimeError("formal runs require a clean worktree; commit first")
    config = Config.from_overrides(
        model=args.model,
        profile=RQ2_PROFILE,
        trace_dir=str(trace_dir),
        rewrite_mode="mask",
    )
    config.seed = args.seed
    profile = RiskAssessor(config).get_profile(RQ2_PROFILE)
    if (profile.tau_I, profile.tau_H) != (RQ2_TAU_I, RQ2_TAU_H):
        raise RuntimeError("RQ2 requires fixed thresholds tau_I=4.5 and tau_H=2.5")
    if args.skip_downstream:
        evaluator = SimpleNamespace(complete=lambda prompt: {"answer": ""})
        eval_temperature = None
    elif args.dataset == "medqa":
        evaluator = OpenAITextEvaluator(
            model=eval_model,
            api_base=eval_api_base,
            api_key=eval_api_key,
            temperature=0.0,
            system_prompt=MEDQA_SYSTEM_PROMPT,
            max_tokens=32,
        )
        eval_temperature = 0.0
    else:
        evaluator = OpenAITextEvaluator(
            model=eval_model,
            api_base=eval_api_base,
            api_key=eval_api_key,
            temperature=0.7,
            system_prompt=None,
            max_tokens=4096,
        )
        eval_temperature = 0.7

    manifest = {
        "experiment": f"RQ2-current-PrivGate-{args.dataset}",
        "dataset_path": str(csv_path),
        "dataset_sha256": _sha256(csv_path),
        "sample_count": expected_count,
        "sample_selection": f"fixed prefix [0,{expected_count})",
        "baseline_audit_path": str(audit_path) if audit_path else None,
        "baseline_audit_sha256": _sha256(audit_path) if audit_path else None,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "protect_model": config.model,
        "ollama_model_record": _ollama_model_record(
            config.model, config.ollama_base_url
        ),
        "protect_client": "ollama-python-sdk",
        "tau_I": profile.tau_I,
        "tau_H": profile.tau_H,
        "temperature": config.temperature,
        "think": False,
        "seed": config.seed,
        "num_ctx": config.num_ctx,
        "rewrite_mode": config.rewrite_mode,
        "call_a_prompt_version": TaskInterpreter.PROMPT_VERSION,
        "call_b_prompt_version": UtilitySlotAssessor.PROMPT_VERSION,
        "eval_model": eval_model,
        "eval_api_base": eval_api_base,
        "eval_temperature": eval_temperature,
        "downstream_enabled": not args.skip_downstream,
    }
    ensure_manifest(manifest_path, manifest)

    indices = select_sample_indices(
        expected_count,
        start_index=args.start_index,
        limit=args.limit,
    )
    completed = load_completed_sample_indices(records_path)
    pending = [index for index in indices if index not in completed]
    print(
        f"[RQ2-{args.dataset}] selected={len(indices)} "
        f"completed={len(indices)-len(pending)} pending={len(pending)}",
        flush=True,
    )
    client = OllamaClient(config)
    service = PrivGateService(config=config, client=client)
    run_id = f"rq2-{args.dataset}-{git_commit[:8]}"
    runner = run_medqa_sample if args.dataset == "medqa" else run_pupa_sample
    for position, index in enumerate(pending, 1):
        print(f"[RQ2-{args.dataset}] {position}/{len(pending)} index={index}", flush=True)
        try:
            record = runner(index, rows[index], service, evaluator, run_id=run_id)
        except KeyboardInterrupt:
            print("[RQ2] interrupted; current sample was not appended", flush=True)
            return 130
        except Exception as exc:
            append_jsonl(
                records_path,
                {
                    "status": "failed",
                    "dataset": args.dataset,
                    "sample_index": index,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
            )
            print(f"[RQ2] failed index={index}: {type(exc).__name__}: {exc}", flush=True)
            continue
        append_jsonl(records_path, record)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
