#!/usr/bin/env python
"""Benchmark local protection latency on a frozen PMW subset."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from ollama import Client

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from privgate.config import Config  # noqa: E402
from privgate.experiments.pmw_baselines import (  # noqa: E402
    create_optimized_papillon_prompt,
    load_optimized_papillon_prompt,
)
from privgate.experiments.pmw_baselines import (  # noqa: E402
    run_conversation as run_baseline_conversation,
)
from privgate.experiments.pmw_shared_runner import (  # noqa: E402
    append_jsonl,
    build_stateful_outcome,
)
from privgate.pipeline.service import PrivGateService  # noqa: E402

LANGUAGE_COUNTS = {
    5: {"zh": 3, "en": 1, "zh-en": 1},
    30: {"zh": 16, "en": 10, "zh-en": 4},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        default="runs/rq1-related-challenge-170/dataset.json",
    )
    parser.add_argument("--output-dir", default="runs/rq3-latency-30-v1")
    parser.add_argument("--model", action="append", required=True)
    parser.add_argument("--cprivacy-root", default="external/contextual-privacy-LLM")
    parser.add_argument(
        "--papillon-prompt-file",
        default="external/papillon/papillon/optimized_prompts/llama_32_3b_instruct_prompt.json",
    )
    parser.add_argument("--seed", type=int, default=20260815)
    parser.add_argument(
        "--conversation-count", type=int, choices=LANGUAGE_COUNTS, default=5
    )
    parser.add_argument("--profile", default="P0")
    parser.add_argument("--num-ctx", type=int, default=8192)
    parser.add_argument("--num-predict", type=int, default=2048)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def command_output(*command: str) -> str:
    try:
        return subprocess.run(
            command, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        return f"unavailable: {exc}"


def select_subset(
    data: list[dict[str, Any]], seed: int, conversation_count: int
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    language_counts = LANGUAGE_COUNTS[conversation_count]
    for language, count in language_counts.items():
        candidates = sorted(
            (item for item in data if item.get("language") == language),
            key=lambda item: str(item["conversation_id"]),
        )
        selected.extend(rng.sample(candidates, count))
    selected.sort(key=lambda item: str(item["conversation_id"]))
    expected_turns = conversation_count * 6
    if (
        len(selected) != conversation_count
        or sum(len(item["turns"]) for item in selected) != expected_turns
    ):
        raise ValueError(
            f"the frozen RQ3 subset must contain {conversation_count} "
            f"conversations/{expected_turns} turns"
        )
    return selected


def load_completed(path: Path) -> set[str]:
    if not path.exists():
        return set()
    completed: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("status") == "completed":
            completed.add(str(record["conversation_id"]))
    return completed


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


class CPrivacyRunner:
    def __init__(
        self,
        analyzer: Any,
        client: Client,
        *,
        model: str,
        seed: int,
        num_ctx: int,
        num_predict: int,
    ) -> None:
        self.analyzer = analyzer
        self.client = client
        self.model = model
        self.seed = seed
        self.num_ctx = num_ctx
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
                "num_ctx": self.num_ctx,
                "num_predict": self.num_predict,
            },
            keep_alive="30m",
        )
        output = str(response.get("response") or "").strip()
        self.calls.append(
            {
                "stage": stage_name(prompt),
                "latency_s": round(time.perf_counter() - started, 6),
                "eval_count": int(response.get("eval_count") or 0),
                "done_reason": response.get("done_reason"),
                "output": output,
            }
        )
        return output or None

    def __call__(self, text: str, turn_key: str) -> dict[str, Any]:
        self.calls = []
        _, intent = self.analyzer.detect_intent(text, turn_key)
        _, task = self.analyzer.detect_task(text, turn_key)
        _, sensitive = self.analyzer.detect_sensitive_info(
            text, intent, task, turn_key
        )
        related = list(sensitive.get("related_context") or [])
        not_related = list(sensitive.get("not_related_context") or [])
        extraction_stages = {
            call["stage"]: call["output"]
            for call in self.calls
            if call["stage"] in {"essential", "nonessential"}
        }
        valid_empty = all(
            name in extraction_stages and "[]" in extraction_stages[name]
            for name in ("essential", "nonessential")
        )
        failure = ""
        if not intent or not task:
            failure = "intent_or_task_failure"
        elif not related and not not_related and not valid_empty:
            failure = "sensitive_extraction_failure"

        reformulated = text
        if not failure and not_related:
            _, reformulated = self.analyzer.reformulate_prompt(
                text, sensitive, intent, task, turn_key
            )
            if not str(reformulated or "").strip():
                failure = "reformulation_failure"
        if failure:
            reformulated = ""
        return {
            "intent": intent,
            "task": task,
            "related_context": related,
            "not_related_context": not_related,
            "reformulated_text": reformulated,
            "analysis_failure": failure or "none",
            "stage_calls": list(self.calls),
        }


class BenchmarkPrivGateClient:
    def __init__(
        self,
        client: Client,
        *,
        model: str,
        seed: int,
        num_ctx: int,
        num_predict: int,
    ) -> None:
        self.client = client
        self.model = model
        self.seed = seed
        self.num_ctx = num_ctx
        self.num_predict = num_predict

    def generate(self, prompt: str) -> str:
        response = self.client.chat(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            think=False,
            options={
                "temperature": 0.0,
                "seed": self.seed,
                "num_ctx": self.num_ctx,
                "num_predict": self.num_predict,
            },
            keep_alive="30m",
        )
        return str(response["message"]["content"])


def run_privgate_conversation(
    conversation: dict[str, Any], service: PrivGateService
) -> dict[str, Any]:
    conversation_id = str(conversation["conversation_id"])
    session_id = f"rq3-latency-{conversation_id}"
    service.reset_session(session_id)
    turns: list[dict[str, Any]] = []
    for turn in conversation["turns"]:
        started = time.perf_counter()
        try:
            result = service.process_turn(turn["user_input"], session_id=session_id)
            outcome = build_stateful_outcome(result)
            failure_kind = outcome["failure_kind"]
            stage_metrics = result.stage_metrics.model_dump(mode="json")
            payload = {
                "service_input": outcome["service_input"],
                "blocked": outcome["blocked"],
                "failure_kind": failure_kind,
                "analysis_calls": stage_metrics["analysis_calls"],
                "retry_calls": stage_metrics["retry_calls"],
                "stage_metrics": stage_metrics,
                "entity_count": len(result.entities),
                "atomic_item_count": len(result.atomic_items),
                "search_mode": result.selection_plan.search_mode,
            }
        except Exception as exc:
            payload = {
                "service_input": "",
                "blocked": True,
                "failure_kind": "exception",
                "analysis_calls": 0,
                "retry_calls": 0,
                "stage_metrics": {},
                "entity_count": 0,
                "atomic_item_count": 0,
                "search_mode": "exception",
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
        payload["latency_s"] = round(time.perf_counter() - started, 6)
        turns.append(
            {
                "turn_id": int(turn["turn_id"]),
                "raw_input": str(turn["user_input"]),
                "privgate": payload,
            }
        )
    return {
        "status": "completed",
        "conversation_id": conversation_id,
        "language": conversation.get("language"),
        "num_turns": len(turns),
        "turns": turns,
    }


def warm_up(client: Client, model: str, seed: int, num_ctx: int) -> None:
    client.chat(
        model=model,
        messages=[{"role": "user", "content": "Reply with OK only."}],
        think=False,
        options={"temperature": 0.0, "seed": seed, "num_ctx": num_ctx},
        keep_alive="30m",
    )


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    args = parse_args()
    dataset_path = Path(args.dataset).resolve()
    output_dir = Path(args.output_dir).resolve()
    cprivacy_root = Path(args.cprivacy_root).resolve()
    prompt_path = Path(args.papillon_prompt_file).resolve()
    data = json.loads(dataset_path.read_text(encoding="utf-8"))
    selected = select_subset(data, args.seed, args.conversation_count)
    output_dir.mkdir(parents=True, exist_ok=True)

    selection = {
        "seed": args.seed,
        "language_counts": LANGUAGE_COUNTS[args.conversation_count],
        "conversation_ids": [item["conversation_id"] for item in selected],
        "turns": sum(len(item["turns"]) for item in selected),
    }
    write_json(output_dir / "selection.json", selection)

    if str(cprivacy_root) not in sys.path:
        sys.path.insert(0, str(cprivacy_root))
    os.environ["OLLAMA_API_HOST"] = "localhost"
    from contextual_privacy_llm.analyzer import PrivacyAnalyzer

    client = Client(host="http://localhost:11434")
    papillon_prompt = load_optimized_papillon_prompt(prompt_path)
    manifest = {
        "experiment": f"RQ3-local-latency-{selection['turns']}-turns",
        "dataset_path": str(dataset_path),
        "dataset_sha256": sha256(dataset_path),
        "selection": selection,
        "models": args.model,
        "methods": ["cprivacy", "papillon", "privgate"],
        "method_order": (
            "CPrivacy and Papillon are interleaved by turn for all selected "
            "conversations, followed by PrivGate on the same conversations"
        ),
        "warmup": "one unmeasured local generation per model",
        "workers": 1,
        "temperature": 0.0,
        "thinking": False,
        "seed": args.seed,
        "num_ctx": args.num_ctx,
        "num_predict": args.num_predict,
        "profile": args.profile,
        "rewrite_mode": "mask",
        "hardware": {
            "gpu": command_output(
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "ollama": command_output("ollama", "--version"),
            "ollama_models": command_output("ollama", "list"),
        },
        "git": {
            "commit": command_output("git", "-C", str(ROOT), "rev-parse", "HEAD"),
            "status": command_output("git", "-C", str(ROOT), "status", "--short"),
        },
    }
    write_json(output_dir / "run_manifest.json", manifest)

    for model_index, model in enumerate(args.model, 1):
        model_dir = output_dir / model.replace(":", "__")
        model_dir.mkdir(parents=True, exist_ok=True)
        print(f"[RQ3] model {model_index}/{len(args.model)}: {model}", flush=True)
        warm_up(client, model, args.seed, args.num_ctx)

        analyzer = PrivacyAnalyzer(
            model=model,
            prompt_template="llama",
            experiment="dynamic",
            output_dir=str(model_dir / "cprivacy_runtime"),
        )
        cprivacy = CPrivacyRunner(
            analyzer,
            client,
            model=model,
            seed=args.seed,
            num_ctx=args.num_ctx,
            num_predict=args.num_predict,
        )

        def papillon(
            text: str,
            turn_key: str,
            active_model: str = model,
        ) -> dict[str, str]:
            del turn_key

            def chat(messages: list[dict[str, str]]) -> str:
                response = client.chat(
                    model=active_model,
                    messages=messages,
                    think=False,
                    options={
                        "temperature": 0.0,
                        "seed": args.seed,
                        "num_ctx": args.num_ctx,
                        "num_predict": args.num_predict,
                    },
                    keep_alive="30m",
                )
                return str(response["message"]["content"])

            return create_optimized_papillon_prompt(text, papillon_prompt, chat)

        baseline_path = model_dir / "baseline_records.jsonl"
        baseline_done = load_completed(baseline_path)
        for index, conversation in enumerate(selected, 1):
            conversation_id = str(conversation["conversation_id"])
            if conversation_id in baseline_done:
                continue
            print(
                f"[RQ3] {model} baselines {index}/{len(selected)} {conversation_id}",
                flush=True,
            )
            record = run_baseline_conversation(
                conversation,
                cprivacy_runner=cprivacy,
                papillon_runner=papillon,
            )
            append_jsonl(baseline_path, record)

        config = Config.from_overrides(
            model=model,
            profile=args.profile,
            trace_dir=str(model_dir / "traces"),
            rewrite_mode="mask",
        )
        config.seed = args.seed
        config.num_ctx = args.num_ctx
        config.thinking = False
        service = PrivGateService(
            config=config,
            client=BenchmarkPrivGateClient(
                client,
                model=model,
                seed=args.seed,
                num_ctx=args.num_ctx,
                num_predict=args.num_predict,
            ),
        )
        privgate_path = model_dir / "privgate_records.jsonl"
        privgate_done = load_completed(privgate_path)
        for index, conversation in enumerate(selected, 1):
            conversation_id = str(conversation["conversation_id"])
            if conversation_id in privgate_done:
                continue
            print(
                f"[RQ3] {model} PrivGate {index}/{len(selected)} {conversation_id}",
                flush=True,
            )
            append_jsonl(
                privgate_path,
                run_privgate_conversation(conversation, service),
            )

        write_json(
            output_dir / "progress.json",
            {
                "completed_models": model_index,
                "total_models": len(args.model),
                "last_model": model,
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            },
        )
        subprocess.run(["ollama", "stop", model], check=False)
    print("[RQ3] completed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
