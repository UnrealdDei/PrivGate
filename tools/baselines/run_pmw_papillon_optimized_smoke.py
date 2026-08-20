#!/usr/bin/env python
"""Rerun only Papillon with its official Llama-3.2-3B optimized prompt."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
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
    rerun_papillon_conversation,
)

DEFAULT_IDS = ("wc_synth_0063", "wc_synth_0097", "wc_synth_0156")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-records",
        default="runs/rq1-public-pool-baselines-e2b/conversation_records.jsonl",
    )
    parser.add_argument(
        "--prompt-file",
        default="external/papillon/papillon/optimized_prompts/llama_32_3b_instruct_prompt.json",
    )
    parser.add_argument(
        "--output-dir",
        default="runs/rq1-public-pool-baselines-papillon-opt-l32-3b",
    )
    parser.add_argument("--model", default="gemma4:e2b")
    parser.add_argument("--ollama-base-url", default="http://localhost:11434")
    parser.add_argument("--conversation-id", action="append")
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_jsonl(path: Path) -> dict[str, dict[str, Any]]:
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


def main() -> int:
    args = parse_args()
    source_path = Path(args.source_records).resolve()
    prompt_path = Path(args.prompt_file).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    selected_ids = tuple(args.conversation_id or DEFAULT_IDS)
    frozen = _load_jsonl(source_path)
    missing = sorted(set(selected_ids) - set(frozen))
    if missing:
        raise ValueError(f"missing frozen baseline records: {missing}")

    prompt = load_optimized_papillon_prompt(prompt_path)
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
        "experiment": "RQ1-PMW-Papillon-optimized-prompt-smoke",
        "conversation_ids": list(selected_ids),
        "source_records": str(source_path),
        "source_records_sha256": _sha256(source_path),
        "model": args.model,
        "model_host": "local Ollama",
        "papillon_prompt_file": str(prompt_path),
        "papillon_prompt_sha256": _sha256(prompt_path),
        "effective_instruction_sha256": hashlib.sha256(
            prompt["instruction"].encode("utf-8")
        ).hexdigest(),
        "task_preservation_suffix": PAPILLON_TASK_PRESERVATION_SUFFIX,
        "papillon_source_commit": "9db28b7d87eb682e9bd2840a4764521458dcc26f",
        "papillon_source_tag": "papillon_v1.0",
        "turn_context": "current user turn only",
        "temperature": 0.0,
        "seed": 20260812,
        "frozen_methods": ["cprivacy"],
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    records_path = output_dir / "conversation_records.jsonl"
    completed = set(_load_jsonl(records_path)) if records_path.exists() else set()
    pending = [
        conversation_id
        for conversation_id in selected_ids
        if conversation_id not in completed
    ]
    print(f"[PAPILLON-OPT] selected={len(selected_ids)} pending={len(pending)}", flush=True)
    for index, conversation_id in enumerate(pending, 1):
        print(f"[PAPILLON-OPT] {index}/{len(pending)} {conversation_id}", flush=True)
        record = rerun_papillon_conversation(
            frozen[conversation_id],
            papillon_runner,
        )
        _append_jsonl(records_path, record)
        failures = sum(
            turn["papillon"]["failure_kind"] != "none" for turn in record["turns"]
        )
        print(
            f"[PAPILLON-OPT] completed={conversation_id} failures={failures}",
            flush=True,
        )

    records = _load_jsonl(records_path)
    selected_records = [records[conversation_id] for conversation_id in selected_ids]
    turns = [turn for record in selected_records for turn in record["turns"]]
    outputs = [turn["papillon"]["service_input"] for turn in turns]
    raw_inputs = [turn["raw_input"] for turn in turns]
    diagnostics = {
        "conversations": len(selected_records),
        "turns": len(turns),
        "nonempty_outputs": sum(bool(output.strip()) for output in outputs),
        "failures": sum(
            turn["papillon"]["failure_kind"] != "none" for turn in turns
        ),
        "mean_output_to_input_char_ratio": round(
            sum(
                len(output) / max(1, len(raw))
                for output, raw in zip(outputs, raw_inputs, strict=True)
            )
            / len(turns),
            4,
        ),
        "wrapper_or_rationale_outputs": sum(
            "<rationale>" in output.casefold()
            or "<created_prompt>" in output.casefold()
            or output.startswith("```")
            for output in outputs
        ),
    }
    (output_dir / "quality_summary.json").write_text(
        json.dumps(diagnostics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[PAPILLON-OPT] quality={json.dumps(diagnostics)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
