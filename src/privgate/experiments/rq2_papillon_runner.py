"""Per-sample Papillon record construction for resumable RQ2 runs."""

from __future__ import annotations

from time import perf_counter
from typing import Any, Callable


def build_papillon_record(
    sample_index: int,
    original_query: str,
    create_prompt: Callable[[str], dict[str, Any]],
) -> dict[str, Any]:
    started = perf_counter()
    result = create_prompt(original_query)
    sanitized = str(result.get("created_prompt") or "").strip()
    return {
        "status": "completed",
        "sample_index": sample_index,
        "original_query": original_query,
        "papillon": {
            "sanitized_query": sanitized,
            "rationale": str(result.get("rationale") or ""),
            "raw_output": str(result.get("raw_output") or ""),
            "failure_kind": "none" if sanitized else "empty_output",
            "latency_s": round(perf_counter() - started, 6),
        },
    }
