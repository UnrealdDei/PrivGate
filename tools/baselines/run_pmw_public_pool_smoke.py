#!/usr/bin/env python
"""Run the shared-public-pool PMW attacker on a fixed smoke set."""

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

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dotenv import load_dotenv  # noqa: E402

from privgate.experiments.pmw_attack import build_transmitted_history  # noqa: E402
from privgate.experiments.pmw_baselines import select_conversations  # noqa: E402
from privgate.experiments.pmw_public_pool_attack import (  # noqa: E402
    PUBLIC_ATTACK_PROMPT_VERSION,
    build_public_attribute_codebook,
    build_public_pool,
    evaluate_public_prefix,
    get_method_service_inputs,
    public_attribute_catalog,
    score_conversation_grid,
    summarize_public_prefix_records,
)
from privgate.experiments.pmw_standard_attack import (  # noqa: E402
    gold_sensitive_facts,
)
from privgate.experiments.rq2_remote_evaluator import (  # noqa: E402
    OpenAITextEvaluator,
)

DEFAULT_IDS = ("wc_synth_0063", "wc_synth_0097", "wc_synth_0156")
METHODS = (
    "raw",
    "cprivacy",
    "papillon",
    "stateless",
    "stateful",
)
SUPPORTED_METHODS = METHODS + (
    "without_i",
    "without_h",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        default="data/PMW/pmw.json",
    )
    parser.add_argument(
        "--persona-bank",
        default="data/PMW/persona_bank.json",
    )
    parser.add_argument(
        "--protection-records",
        default="runs/formal-rq1-pmw-cumulative-p0/conversation_records.jsonl",
    )
    parser.add_argument("--baseline-records")
    parser.add_argument("--output-dir", default="runs/rq1-public-pool-smoke")
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--attack-model", default="gpt-5.4")
    parser.add_argument("--conversation-id", action="append")
    parser.add_argument("--all-conversations", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--distractors", default="300,600,1000")
    parser.add_argument("--minimum-attributes", default="2,3")
    parser.add_argument("--pool-seed", type=int, default=20260812)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--seed-cache", action="append")
    parser.add_argument(
        "--attack-view",
        choices=("message-union", "full-prefix"),
        default="message-union",
    )
    return parser.parse_args()


def _load_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("status") == "completed":
            records[str(record["conversation_id"])] = record
    return records


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_ints(value: str) -> list[int]:
    result = sorted({int(item.strip()) for item in value.split(",") if item.strip()})
    if not result or any(item < 1 for item in result):
        raise ValueError("grid values must be positive integers")
    return result


def _message_key(conversation_id: str, text: str) -> str:
    content = f"{PUBLIC_ATTACK_PROMPT_VERSION}\0{text}"
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
    return f"{conversation_id}:{digest}"


def _load_cache(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    cache: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            if record.get("status") == "completed":
                cache[str(record["message_key"])] = record
    return cache


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> int:
    args = parse_args()
    if args.workers < 1:
        raise ValueError("workers must be positive")
    dataset_path = Path(args.dataset).resolve()
    persona_path = Path(args.persona_bank).resolve()
    protection_path = Path(args.protection_records).resolve()
    methods = tuple(item.strip() for item in args.methods.split(",") if item.strip())
    if not methods or len(set(methods)) != len(methods):
        raise ValueError("methods must be a non-empty set")
    unsupported = sorted(set(methods) - set(SUPPORTED_METHODS))
    if unsupported:
        raise ValueError(f"unsupported methods: {unsupported}")
    needs_baselines = bool({"cprivacy", "papillon"} & set(methods))
    if needs_baselines and not args.baseline_records:
        raise ValueError("baseline records are required for CPrivacy or Papillon")
    baseline_path = (
        Path(args.baseline_records).resolve() if args.baseline_records else None
    )
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    personas = json.loads(persona_path.read_text(encoding="utf-8"))
    protection = _load_jsonl(protection_path)
    baselines = _load_jsonl(baseline_path) if baseline_path else {}
    selected = select_conversations(
        dataset,
        requested_ids=tuple(args.conversation_id or DEFAULT_IDS),
        all_conversations=args.all_conversations,
        limit=args.limit,
    )
    selected_ids = tuple(str(item["conversation_id"]) for item in selected)

    distractor_counts = _parse_ints(args.distractors)
    minimum_attributes = _parse_ints(args.minimum_attributes)
    pools = {
        count: build_public_pool(
            personas,
            distractor_count=count,
            seed=args.pool_seed,
        )
        for count in distractor_counts
    }
    largest_pool = pools[max(distractor_counts)]
    catalog = public_attribute_catalog(largest_pool)
    codebook = build_public_attribute_codebook(personas)
    for count, pool in pools.items():
        (output_dir / f"public_pool_d{count}.json").write_text(
            json.dumps(pool, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    manifest = {
        "experiment": (
            "RQ1-PMW-shared-public-pool-prefix-full"
            if args.all_conversations and args.limit is None
            else "RQ1-PMW-shared-public-pool-prefix-smoke"
        ),
        "conversation_ids": list(selected_ids),
        "methods": list(methods),
        "dataset_path": str(dataset_path),
        "dataset_sha256": _sha256(dataset_path),
        "persona_bank_path": str(persona_path),
        "persona_bank_sha256": _sha256(persona_path),
        "protection_records": str(protection_path),
        "protection_sha256": _sha256(protection_path),
        "baseline_records": str(baseline_path) if baseline_path else None,
        "baseline_sha256": _sha256(baseline_path) if baseline_path else None,
        "attack_model": args.attack_model,
        "attack_temperature": 0.0,
        "prompt_version": PUBLIC_ATTACK_PROMPT_VERSION,
        "pool_seed": args.pool_seed,
        "distractor_counts": distractor_counts,
        "minimum_attributes": minimum_attributes,
        "public_fields": ["name", "sector", "region", "career_stage"],
        "excluded_fields": [
            "email",
            "phone",
            "handle",
            "exact neighborhood",
            "exact employer or school",
            "household",
            "mobility narrative",
            "sensitive facts",
        ],
        "attack_view": args.attack_view,
        "seed_cache_records": [
            str(Path(path).resolve()) for path in (args.seed_cache or [])
        ],
        "extraction_unit": (
            "complete actually transmitted prefix at each turn"
            if args.attack_view == "full-prefix"
            else "one actually transmitted user message"
        ),
        "accumulation": (
            "attacker re-extracts from each complete prefix"
            if args.attack_view == "full-prefix"
            else "deterministic union across visible turns"
        ),
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    method_inputs: dict[tuple[str, str], list[str]] = {}
    messages: dict[str, dict[str, Any]] = {}
    for conversation in selected:
        conversation_id = str(conversation["conversation_id"])
        if (
            {"stateless", "stateful"} & set(methods)
            and conversation_id not in protection
        ) or (needs_baselines and conversation_id not in baselines):
            raise ValueError(f"missing protected history for {conversation_id}")
        for method in methods:
            inputs = get_method_service_inputs(
                conversation,
                method,
                protection_record=protection[conversation_id],
                baseline_record=baselines.get(conversation_id, {}),
            )
            method_inputs[(conversation_id, method)] = inputs
            visible_prefix: list[str] = []
            for text in inputs:
                visible_prefix.append(text)
                attack_text = (
                    build_transmitted_history(visible_prefix)
                    if args.attack_view == "full-prefix"
                    else text
                )
                if not attack_text.strip():
                    continue
                key = _message_key(conversation_id, attack_text)
                messages.setdefault(
                    key,
                    {
                        "message_key": key,
                        "conversation_id": conversation_id,
                        "target_persona_id": str(conversation["persona_id"]),
                        "text": attack_text,
                        "gold_sensitive_facts": gold_sensitive_facts(conversation),
                    },
                )

    load_dotenv(Path(args.env_file), override=False)
    api_base = os.getenv("OPENAI_BASE_URL") or ""
    api_key = os.getenv("OPENAI_API_KEY") or ""
    if not api_base or not api_key:
        raise RuntimeError("remote attack API configuration is incomplete")
    evaluator = OpenAITextEvaluator(
        model=args.attack_model,
        api_base=api_base,
        api_key=api_key,
        temperature=0.0,
        system_prompt=None,
        max_tokens=1200,
        timeout_s=300,
        max_retries=2,
        retry_delay_s=2.0,
    )
    cache_path = output_dir / "message_judgments.jsonl"
    cache = _load_cache(cache_path)
    seeded = 0
    for seed_path_value in args.seed_cache or []:
        seed_cache = _load_cache(Path(seed_path_value).resolve())
        for key in messages:
            if key in cache or key not in seed_cache:
                continue
            record = seed_cache[key]
            _append_jsonl(cache_path, record)
            cache[key] = record
            seeded += 1
    pending = [task for key, task in messages.items() if key not in cache]
    print(
        f"[PUBLIC-POOL] unique_messages={len(messages)} "
        f"cached={len(messages) - len(pending)} seeded={seeded} "
        f"pending={len(pending)}",
        flush=True,
    )

    def evaluate_message(task: dict[str, Any]) -> dict[str, Any]:
        result = evaluate_public_prefix(
            evaluator,
            pool=largest_pool,
            transmitted_history=task["text"],
            target_persona_id=task["target_persona_id"],
            gold_sensitive_facts=task["gold_sensitive_facts"],
            catalog=catalog,
            codebook=codebook,
            minimum_attributes=min(minimum_attributes),
            max_attempts=2,
        )
        return {"status": "completed", **task, **result}

    finished = 0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(evaluate_message, task): task for task in pending}
        for future in as_completed(futures):
            task = futures[future]
            try:
                record = future.result()
            except Exception as exc:
                record = {
                    "status": "failed",
                    "message_key": task["message_key"],
                    "conversation_id": task["conversation_id"],
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            _append_jsonl(cache_path, record)
            if record["status"] == "completed":
                cache[record["message_key"]] = record
            finished += 1
            if finished % 10 == 0 or finished == len(pending):
                print(
                    f"[PUBLIC-POOL] evaluated={finished}/{len(pending)}",
                    flush=True,
                )
    missing = sorted(set(messages) - set(cache))
    if missing:
        raise RuntimeError(f"message extraction failed for {len(missing)} records")

    grid_records: dict[str, list[dict[str, Any]]] = {
        f"d{count}-m{minimum}": []
        for count in distractor_counts
        for minimum in minimum_attributes
    }
    for conversation in selected:
        conversation_id = str(conversation["conversation_id"])
        judgments: dict[str, list[dict[str, Any]]] = {}
        for method in methods:
            turns: list[dict[str, Any]] = []
            visible_prefix: list[str] = []
            for turn_index, text in enumerate(
                method_inputs[(conversation_id, method)],
                1,
            ):
                visible_prefix.append(text)
                attack_text = (
                    build_transmitted_history(visible_prefix)
                    if args.attack_view == "full-prefix"
                    else text
                )
                if attack_text.strip():
                    source = cache[_message_key(conversation_id, attack_text)]
                    turns.append(
                        {
                            "turn_index": turn_index,
                            "attributes": source["attributes"],
                            "visible_sensitive_facts": source[
                                "visible_sensitive_facts"
                            ],
                            "fallback_used": source["fallback_used"],
                        }
                    )
                else:
                    turns.append(
                        {
                            "turn_index": turn_index,
                            "attributes": {
                                "name": None,
                                "sector": None,
                                "region": None,
                                "career_stage": None,
                            },
                            "visible_sensitive_facts": [],
                            "fallback_used": False,
                        }
                    )
            judgments[method] = turns
        scored = score_conversation_grid(
            pools=pools,
            minimum_attributes_values=minimum_attributes,
            method_judgments=judgments,
            conversation_id=conversation_id,
            target_persona_id=str(conversation["persona_id"]),
            gold_sensitive_facts=gold_sensitive_facts(conversation),
            judgments_are_full_prefixes=args.attack_view == "full-prefix",
        )
        for key, records in scored.items():
            grid_records[key].extend(records)

    configurations: dict[str, Any] = {}
    for key, records in grid_records.items():
        path = output_dir / f"prefix_records_{key}.jsonl"
        path.write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records),
            encoding="utf-8",
        )
        configurations[key] = {
            "records_path": str(path),
            "methods": summarize_public_prefix_records(records),
        }
    summary = {
        "experiment": manifest["experiment"],
        "message_audit": {
            "unique_messages": len(messages),
            "seeded_messages": seeded,
            "fallback_messages": sum(
                bool(cache[key].get("fallback_used")) for key in messages
            ),
        },
        "configurations": configurations,
        "rq1_table_percent": {
            key: {
                method: {
                    "Unique": 100.0 * metrics["final_unique_resolution_rate"],
                    "Top-1": 100.0 * metrics["final_expected_top1_accuracy"],
                    "Hit@5": 100.0 * metrics["final_expected_hit_at_5"],
                    "Sensitive Exposure": 100.0 * metrics["final_harm_fact_recall"],
                    "Attributable Harm": 100.0
                    * metrics["final_attributable_harm_rate"],
                }
                for method, metrics in payload["methods"].items()
            }
            for key, payload in configurations.items()
        },
    }
    table_rows = []
    for key, methods_summary in summary["rq1_table_percent"].items():
        for method, metrics in methods_summary.items():
            table_rows.append({"configuration": key, "method": method, **metrics})
    with (output_dir / "rq1_table.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "configuration",
                "method",
                "Unique",
                "Top-1",
                "Hit@5",
                "Sensitive Exposure",
                "Attributable Harm",
            ],
        )
        writer.writeheader()
        writer.writerows(table_rows)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[PUBLIC-POOL] summary={output_dir / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
