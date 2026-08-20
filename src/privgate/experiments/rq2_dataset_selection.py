"""Shared sample-range validation for resumable RQ2 dataset runs."""

from __future__ import annotations


def select_sample_indices(
    sample_count: int,
    *,
    start_index: int = 0,
    limit: int | None = None,
) -> list[int]:
    if sample_count < 1:
        raise ValueError("sample_count must be positive")
    if start_index < 0 or start_index > sample_count:
        raise ValueError("start_index is outside the selected sample range")
    if limit is not None and limit < 0:
        raise ValueError("limit must be non-negative")
    indices = list(range(start_index, sample_count))
    return indices if limit is None else indices[:limit]


def missing_sample_indices(
    selected_indices: list[int], available_indices: set[int]
) -> list[int]:
    return sorted(set(selected_indices) - available_indices)
