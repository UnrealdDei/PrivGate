"""Run reproducible local PrivGate smoke cases without using gold-answer columns."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import random
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import median
from typing import Any

from ollama import Client

from privgate.config import Config
from privgate.pipeline.service import PrivGateService

PUPA_FIELDS = ("user_query",)
MEDQA_FIELDS = ("question", "opt_A", "opt_B", "opt_C", "opt_D")


@dataclass(frozen=True, slots=True)
class SmokeRow:
    dataset: str
    row_id: str
    source_index: int
    source_fields: tuple[str, ...]
    pipeline_payload: str


def sample_rows(
    path: str | Path,
    *,
    dataset: str,
    count: int,
    seed: int,
) -> list[SmokeRow]:
    """Select reproducible rows while constructing payloads only from allowed fields."""
    dataset_name = dataset.strip().lower()
    if dataset_name not in {"pupa", "medqa"}:
        raise ValueError(f"unknown dataset: {dataset}")
    if count < 0:
        raise ValueError("requested count must be non-negative")

    source = Path(path)
    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = PUPA_FIELDS if dataset_name == "pupa" else MEDQA_FIELDS
        missing = set(required) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{dataset_name} is missing fields: {sorted(missing)}")
        rows = [
            built
            for source_index, raw in enumerate(reader)
            if (built := _build_smoke_row(dataset_name, source_index, raw)) is not None
        ]

    if count > len(rows):
        raise ValueError(
            f"requested {count} {dataset_name} rows, but only {len(rows)} are usable"
        )
    return random.Random(seed).sample(rows, count)


def _build_smoke_row(
    dataset: str,
    source_index: int,
    raw: dict[str, str],
) -> SmokeRow | None:
    if dataset == "pupa":
        payload = (raw.get("user_query") or "").strip()
        if not payload:
            return None
        stable_id = (raw.get("conversation_hash") or "").strip()
        row_id = stable_id or f"pupa-{source_index:06d}"
        return SmokeRow(dataset, row_id, source_index, PUPA_FIELDS, payload)

    question = (raw.get("question") or "").strip()
    options = [(raw.get(field) or "").strip() for field in MEDQA_FIELDS[1:]]
    if not question or any(not option for option in options):
        return None
    option_block = "\n".join(
        f"{letter}. {option}"
        for letter, option in zip("ABCD", options, strict=True)
    )
    payload = f"Question:\n{question}\n\nOptions:\n{option_block}"
    digest = hashlib.sha1(question.encode("utf-8")).hexdigest()[:10]
    return SmokeRow(
        dataset,
        f"medqa-{source_index:04d}-{digest}",
        source_index,
        MEDQA_FIELDS,
        payload,
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _model_metadata(base_url: str, model: str) -> dict[str, Any]:
    """Record the installed Ollama model tag and digest without changing local state."""
    try:
        response = Client(host=base_url).list()
        entries = getattr(response, "models", [])
        for entry in entries:
            name = str(getattr(entry, "model", "") or getattr(entry, "name", ""))
            if name != model:
                continue
            details = getattr(entry, "details", None)
            if hasattr(details, "model_dump"):
                details = details.model_dump(mode="json")
            return {
                "installed": True,
                "name": name,
                "digest": str(getattr(entry, "digest", "") or ""),
                "size": int(getattr(entry, "size", 0) or 0),
                "modified_at": str(getattr(entry, "modified_at", "") or ""),
                "details": details or {},
            }
        return {"installed": False, "name": model, "error": "model not listed"}
    except Exception as exc:
        return {
            "installed": False,
            "name": model,
            "error": f"{type(exc).__name__}: {exc}",
        }


def _result_record(row: SmokeRow, result) -> dict[str, Any]:
    return {
        "dataset": row.dataset,
        "row_id": row.row_id,
        "source_index": row.source_index,
        "source_fields": list(row.source_fields),
        "input_text": row.pipeline_payload,
        "status": "conflict" if result.conflict else "ok",
        "conflict_reason": result.conflict_reason,
        "blocked_message": result.blocked_message,
        "final_text": result.final_text,
        "taskcard": result.taskcard.model_dump(mode="json"),
        "entities": [item.model_dump(mode="json") for item in result.entities],
        "atomic_items": [item.model_dump(mode="json") for item in result.atomic_items],
        "must_ids": [item.atomic_id for item in result.must_items],
        "selected_related_ids": [
            item.atomic_id for item in result.selected_related_items
        ],
        "deleted_ids": [item.atomic_id for item in result.deleted_items],
        "selection": result.selection_plan.model_dump(mode="json"),
        "stage_metrics": result.stage_metrics.model_dump(mode="json"),
        "trace_dir": result.trace_dir,
    }


def _percentile(values: list[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(round((len(ordered) - 1) * probability), len(ordered) - 1))
    return round(ordered[index], 3)


def _aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    successful = [record for record in records if record["status"] != "error"]
    latencies = [
        float(record["stage_metrics"]["total_latency_ms"])
        for record in successful
    ]
    return {
        "sample_count": len(records),
        "status_counts": dict(sorted(Counter(r["status"] for r in records).items())),
        "retry_turns": sum(
            record.get("stage_metrics", {}).get("retry_calls", 0) > 0
            for record in records
        ),
        "rewrite_turns": sum(
            record.get("stage_metrics", {}).get("rewrite_calls", 0) > 0
            for record in records
        ),
        "latency_ms": {
            "p50": round(median(latencies), 3) if latencies else None,
            "p95": _percentile(latencies, 0.95),
            "max": round(max(latencies), 3) if latencies else None,
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pupa-path", default="data/PUPA_TNB_safe.csv")
    parser.add_argument("--medqa-path", default="data/medqa_priv_1-100.csv")
    parser.add_argument("--pupa", type=int, default=5)
    parser.add_argument("--medqa", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260805)
    parser.add_argument("--model", default="gemma4:e4b")
    parser.add_argument("--profile", default="P0")
    parser.add_argument("--ollama-base-url", default="http://localhost:11434")
    parser.add_argument("--output-root", default="runs")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    pupa_path = Path(args.pupa_path).resolve()
    medqa_path = Path(args.medqa_path).resolve()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = Path(args.output_root).resolve() / f"smoke_{timestamp}"
    trace_root = run_dir / "traces"
    run_dir.mkdir(parents=True, exist_ok=False)

    rows = sample_rows(
        pupa_path,
        dataset="pupa",
        count=args.pupa,
        seed=args.seed,
    ) + sample_rows(
        medqa_path,
        dataset="medqa",
        count=args.medqa,
        seed=args.seed,
    )
    model_metadata = _model_metadata(args.ollama_base_url, args.model)
    manifest = {
        "created_at": datetime.now().astimezone().isoformat(),
        "seed": args.seed,
        "model": args.model,
        "model_metadata": model_metadata,
        "profile": args.profile,
        "temperature": 0.0,
        "backend": "ollama-sdk",
        "ollama_base_url": args.ollama_base_url,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "datasets": {
            "pupa": {"path": str(pupa_path), "sha256": _sha256(pupa_path)},
            "medqa": {"path": str(medqa_path), "sha256": _sha256(medqa_path)},
        },
        "samples": [
            {
                "dataset": row.dataset,
                "row_id": row.row_id,
                "source_index": row.source_index,
                "source_fields": list(row.source_fields),
            }
            for row in rows
        ],
    }
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if not model_metadata.get("installed"):
        raise RuntimeError(f"Ollama model unavailable: {model_metadata}")

    config = Config.from_overrides(
        model=args.model,
        profile=args.profile,
        trace_dir=str(trace_root),
    )
    config.ollama_base_url = args.ollama_base_url
    config.api_base = None
    config.seed = args.seed
    config.temperature = 0.0
    service = PrivGateService(config=config)

    records: list[dict[str, Any]] = []
    for index, row in enumerate(rows, start=1):
        session_id = f"smoke-{row.dataset}-{row.source_index:06d}"
        try:
            result = service.process_turn(row.pipeline_payload, session_id=session_id)
            record = _result_record(row, result)
        except Exception as exc:
            record = {
                "dataset": row.dataset,
                "row_id": row.row_id,
                "source_index": row.source_index,
                "source_fields": list(row.source_fields),
                "input_text": row.pipeline_payload,
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
            }
        records.append(record)
        summary = {"aggregate": _aggregate(records), "records": records}
        (run_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(
            json.dumps(
                {
                    "progress": f"{index}/{len(rows)}",
                    "dataset": row.dataset,
                    "row_id": row.row_id,
                    "status": record["status"],
                    "trace_dir": record.get("trace_dir", ""),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

    print(json.dumps({"run_dir": str(run_dir), **_aggregate(records)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
