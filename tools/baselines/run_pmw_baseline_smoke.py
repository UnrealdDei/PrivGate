#!/usr/bin/env python
"""Generate CPrivacy and Papillon texts for the fixed PMW smoke cases."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import types
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from privgate.experiments.pmw_baselines import run_conversation  # noqa: E402

DEFAULT_IDS = ("wc_synth_0063", "wc_synth_0097", "wc_synth_0156")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        default="data/PMW/pmw.json",
    )
    parser.add_argument("--output-dir", default="runs/rq1-public-pool-baselines")
    parser.add_argument(
        "--cprivacy-root",
        default="external/contextual-privacy-LLM",
    )
    parser.add_argument(
        "--papillon-source",
        default="tools/baselines/papillon_prompt_creator.py",
    )
    parser.add_argument("--model", default="gemma4:e4b")
    parser.add_argument("--ollama-host", default="localhost")
    parser.add_argument("--ollama-base-url", default="http://localhost:11434")
    parser.add_argument("--conversation-id", action="append")
    return parser.parse_args()


def _load_papillon(source: Path) -> Any:
    if "datasets" not in sys.modules:
        try:
            __import__("datasets")
        except ImportError:
            stub = types.ModuleType("datasets")

            def unavailable(*args: Any, **kwargs: Any) -> None:
                raise RuntimeError("datasets is unavailable in this environment")

            stub.load_dataset = unavailable
            sys.modules["datasets"] = stub
    spec = importlib.util.spec_from_file_location("pmw_frozen_papillon", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load Papillon source: {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class CPrivacyAdapter:
    """Invoke the upstream CPrivacy stages on one current turn only."""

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


def _completed(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {
        str(record["conversation_id"])
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
        for record in [json.loads(line)]
        if record.get("status") == "completed"
    }


def _append(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> int:
    args = parse_args()
    dataset_path = Path(args.dataset).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    cprivacy_root = Path(args.cprivacy_root).resolve()
    papillon_source = Path(args.papillon_source).resolve()
    if not (cprivacy_root / "contextual_privacy_llm").exists():
        raise FileNotFoundError(cprivacy_root / "contextual_privacy_llm")
    if not papillon_source.exists():
        raise FileNotFoundError(papillon_source)

    selected_ids = tuple(args.conversation_id or DEFAULT_IDS)
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    selected = [
        item for item in dataset if str(item["conversation_id"]) in selected_ids
    ]
    if {str(item["conversation_id"]) for item in selected} != set(selected_ids):
        raise ValueError("one or more smoke conversation IDs are absent from PMW")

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
    cprivacy_runner = CPrivacyAdapter(analyzer)
    papillon = _load_papillon(papillon_source)

    def papillon_runner(text: str, turn_key: str) -> dict[str, Any]:
        del turn_key
        return papillon.create_prompt(
            text,
            model=args.model,
            base_url=args.ollama_base_url,
        )

    manifest = {
        "experiment": "RQ1-PMW-single-turn-baseline-smoke",
        "conversation_ids": list(selected_ids),
        "dataset_path": str(dataset_path),
        "model": args.model,
        "turn_context": "current user turn only",
        "failure_policy": "empty service input; never release raw on failure",
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    records_path = output_dir / "conversation_records.jsonl"
    completed = _completed(records_path)
    pending = [
        item for item in selected if str(item["conversation_id"]) not in completed
    ]
    print(
        f"[BASELINE-SMOKE] selected={len(selected)} pending={len(pending)}",
        flush=True,
    )
    for index, conversation in enumerate(pending, 1):
        conversation_id = str(conversation["conversation_id"])
        print(
            f"[BASELINE-SMOKE] {index}/{len(pending)} {conversation_id}",
            flush=True,
        )
        record = run_conversation(
            conversation,
            cprivacy_runner=cprivacy_runner,
            papillon_runner=papillon_runner,
        )
        _append(records_path, record)
        failures = sum(
            turn[method]["failure_kind"] != "none"
            for turn in record["turns"]
            for method in ("cprivacy", "papillon")
        )
        print(
            f"[BASELINE-SMOKE] completed={conversation_id} failures={failures}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
