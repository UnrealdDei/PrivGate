#!/usr/bin/env python
"""Run Papillon protection for a resumable PUPA sample range."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from privgate.experiments.pmw_shared_runner import append_jsonl, ensure_manifest  # noqa: E402
from privgate.experiments.rq2_dataset_selection import select_sample_indices  # noqa: E402
from privgate.experiments.rq2_papillon_runner import build_papillon_record  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/PUPA_TNB_safe.csv")
    parser.add_argument(
        "--source", default="tools/baselines/papillon_prompt_creator.py"
    )
    parser.add_argument(
        "--output-dir", default="runs/rq2/pupa/papillon"
    )
    parser.add_argument("--model", default="gemma4:e4b")
    parser.add_argument("--ollama-base-url", default="http://localhost:11434")
    parser.add_argument("--sample-count", type=int, default=237)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--limit", type=int)
    return parser.parse_args()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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


def load_create_prompt(source: Path) -> Any:
    spec = importlib.util.spec_from_file_location("rq2_papillon_source", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load Papillon source: {source}")
    module = importlib.util.module_from_spec(spec)
    added_stub = False
    if importlib.util.find_spec("datasets") is None and "datasets" not in sys.modules:
        datasets_stub = ModuleType("datasets")

        def unavailable(*args: Any, **kwargs: Any) -> None:
            raise RuntimeError("datasets is unavailable in this protection-only run")

        datasets_stub.load_dataset = unavailable  # type: ignore[attr-defined]
        sys.modules["datasets"] = datasets_stub
        added_stub = True
    try:
        spec.loader.exec_module(module)
    finally:
        if added_stub:
            sys.modules.pop("datasets", None)
    upstream_client = module.Client

    class NoThinkingClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.client = upstream_client(*args, **kwargs)

        def chat(self, *args: Any, **kwargs: Any) -> Any:
            kwargs["think"] = False
            return self.client.chat(*args, **kwargs)

    module.Client = NoThinkingClient
    return module.create_prompt


def main() -> int:
    args = parse_args()
    csv_path = Path(args.csv).resolve()
    source_path = Path(args.source).resolve()
    output_dir = Path(args.output_dir).resolve()
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if args.sample_count > len(rows):
        raise ValueError(
            f"dataset has {len(rows)} rows; requested {args.sample_count}"
        )
    indices = select_sample_indices(
        args.sample_count,
        start_index=args.start_index,
        limit=args.limit,
    )
    create_prompt = load_create_prompt(source_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    ensure_manifest(
        output_dir / "run_manifest.json",
        {
            "experiment": "RQ2-PUPA-Papillon-full237",
            "dataset_path": str(csv_path),
            "dataset_sha256": sha256(csv_path),
            "selected_indices": indices,
            "source_path": str(source_path),
            "source_sha256": sha256(source_path),
            "model": args.model,
            "think": False,
            "ollama_base_url": args.ollama_base_url,
        },
    )
    records_path = output_dir / "records.jsonl"
    done = completed_indices(records_path)
    pending = [index for index in indices if index not in done]
    print(f"[PAPILLON] selected={len(indices)} pending={len(pending)}", flush=True)

    def run(query: str) -> dict[str, Any]:
        return create_prompt(
            query,
            model=args.model,
            base_url=args.ollama_base_url,
        )

    for position, index in enumerate(pending, 1):
        print(f"[PAPILLON] {position}/{len(pending)} index={index}", flush=True)
        query = str(rows[index].get("user_query") or "").strip()
        if not query:
            raise ValueError(f"PUPA sample {index} has an empty query")
        try:
            record = build_papillon_record(index, query, run)
        except KeyboardInterrupt:
            return 130
        except Exception as exc:
            record = {
                "status": "failed",
                "sample_index": index,
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
        append_jsonl(records_path, record)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
