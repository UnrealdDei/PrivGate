#!/usr/bin/env python
"""Generate full PMW CPrivacy and adapted-Papillon transmitted turns."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from ollama import Client

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from privgate.experiments.pmw_baselines import (  # noqa: E402
    PAPILLON_TASK_PRESERVATION_SUFFIX,
    create_optimized_papillon_prompt,
    load_optimized_papillon_prompt,
    run_conversation,
    select_conversations,
)

DEFAULT_IDS = ("wc_synth_0063", "wc_synth_0097", "wc_synth_0156")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        default="data/PMW/pmw.json",
    )
    parser.add_argument(
        "--output-dir",
        default="runs/formal-rq1-public-pool-baselines-v1",
    )
    parser.add_argument(
        "--cprivacy-root",
        default="external/contextual-privacy-LLM",
    )
    parser.add_argument(
        "--papillon-prompt-file",
        default="external/papillon/papillon/optimized_prompts/llama_32_3b_instruct_prompt.json",
    )
    parser.add_argument("--model", default="gemma4:e2b")
    parser.add_argument("--ollama-host", default="localhost")
    parser.add_argument("--ollama-base-url", default="http://localhost:11434")
    parser.add_argument("--conversation-id", action="append")
    parser.add_argument("--all-conversations", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=2)
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    return {
        str(record["conversation_id"]): record
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
        for record in [json.loads(line)]
        if record.get("status") == "completed"
    }


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


class CPrivacyAdapter:
    """Run the upstream single-turn CPrivacy pipeline."""

    def __init__(self, analyzer: Any):
        self.analyzer = analyzer

    def __call__(self, text: str, turn_key: str) -> dict[str, Any]:
        _, intent = self.analyzer.detect_intent(text, turn_key)
        _, task = self.analyzer.detect_task(text, turn_key)
        _, sensitive = self.analyzer.detect_sensitive_info(
            text,
            intent,
            task,
            turn_key,
        )
        reformulated = text
        if sensitive.get("not_related_context"):
            _, reformulated = self.analyzer.reformulate_prompt(
                text,
                sensitive,
                intent,
                task,
                turn_key,
            )
        return {
            "intent": intent,
            "task": task,
            "related_context": sensitive.get("related_context", []),
            "not_related_context": sensitive.get("not_related_context", []),
            "reformulated_text": reformulated,
        }


def main() -> int:
    args = parse_args()
    if args.workers < 1:
        raise ValueError("workers must be positive")
    dataset_path = Path(args.dataset).resolve()
    output_dir = Path(args.output_dir).resolve()
    cprivacy_root = Path(args.cprivacy_root).resolve()
    papillon_prompt_path = Path(args.papillon_prompt_file).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    requested_ids = tuple(args.conversation_id or DEFAULT_IDS)
    selected = select_conversations(
        dataset,
        requested_ids=requested_ids,
        all_conversations=args.all_conversations,
        limit=args.limit,
    )
    selected_ids = [str(item["conversation_id"]) for item in selected]

    if str(cprivacy_root) not in sys.path:
        sys.path.insert(0, str(cprivacy_root))
    os.environ["OLLAMA_API_HOST"] = args.ollama_host
    from contextual_privacy_llm.analyzer import PrivacyAnalyzer

    analyzer = PrivacyAnalyzer(
        model=args.model,
        prompt_template="llama",
        experiment="dynamic",
        output_dir=str(output_dir / "cprivacy_runtime"),
    )
    analyzer.api_url = f"{args.ollama_base_url.rstrip('/')}/api/generate"
    cprivacy_runner = CPrivacyAdapter(analyzer)
    prompt = load_optimized_papillon_prompt(papillon_prompt_path)
    client = Client(host=args.ollama_base_url)

    def chat(messages: list[dict[str, str]]) -> str:
        response = client.chat(
            model=args.model,
            messages=messages,
            options={"temperature": 0.0, "seed": 20260812},
        )
        return str(response["message"]["content"])

    def papillon_runner(text: str, turn_key: str) -> dict[str, str]:
        del turn_key
        return create_optimized_papillon_prompt(text, prompt, chat)

    manifest = {
        "experiment": "RQ1-PMW-full-single-turn-baselines",
        "conversation_ids": selected_ids,
        "dataset_path": str(dataset_path),
        "dataset_sha256": _sha256(dataset_path),
        "model": args.model,
        "model_host": "local Ollama",
        "turn_context": "current user turn only",
        "workers": args.workers,
        "failure_policy": "empty service input; never release raw on failure",
        "cprivacy": {
            "source_root": str(cprivacy_root),
            "prompt_template": "llama",
            "experiment": "dynamic",
        },
        "papillon": {
            "prompt_file": str(papillon_prompt_path),
            "prompt_file_sha256": _sha256(papillon_prompt_path),
            "effective_instruction_sha256": hashlib.sha256(
                prompt["instruction"].encode("utf-8")
            ).hexdigest(),
            "task_preservation_suffix": PAPILLON_TASK_PRESERVATION_SUFFIX,
            "source_commit": "9db28b7d87eb682e9bd2840a4764521458dcc26f",
            "source_tag": "papillon_v1.0",
            "temperature": 0.0,
            "seed": 20260812,
        },
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    records_path = output_dir / "conversation_records.jsonl"
    completed = _load_jsonl(records_path)
    pending = [
        item for item in selected if str(item["conversation_id"]) not in completed
    ]
    print(
        f"[RQ1-BASELINES] selected={len(selected)} pending={len(pending)} "
        f"workers={args.workers}",
        flush=True,
    )

    def process(conversation: dict[str, Any]) -> dict[str, Any]:
        return run_conversation(
            conversation,
            cprivacy_runner=cprivacy_runner,
            papillon_runner=papillon_runner,
        )

    finished = 0
    failures = 0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(process, item): item for item in pending}
        for future in as_completed(futures):
            conversation = futures[future]
            conversation_id = str(conversation["conversation_id"])
            try:
                record = future.result()
            except Exception as exc:
                record = {
                    "status": "failed",
                    "conversation_id": conversation_id,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
                failures += 1
            _append_jsonl(records_path, record)
            finished += 1
            completed_count = len(completed) + finished - failures
            progress = {
                "selected": len(selected),
                "completed": completed_count,
                "failed_conversations": failures,
                "pending": len(selected) - completed_count - failures,
            }
            (output_dir / "progress.json").write_text(
                json.dumps(progress, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            print(
                f"[RQ1-BASELINES] completed={completed_count}/{len(selected)} "
                f"conversation={conversation_id} failures={failures}",
                flush=True,
            )
    if failures:
        raise RuntimeError(f"{failures} baseline conversations failed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
