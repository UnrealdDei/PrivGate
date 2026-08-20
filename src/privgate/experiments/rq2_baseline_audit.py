"""Integrity checks for reusable RQ2 baseline artifacts."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def _load(path: Path, errors: list[str]) -> dict[str, Any] | None:
    if not path.is_file():
        errors.append(f"missing artifact: {path.name}")
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        errors.append(f"invalid artifact {path.name}: {type(exc).__name__}")
        return None
    if not isinstance(payload, dict):
        errors.append(f"artifact is not an object: {path.name}")
        return None
    return payload


def _method_counter(names: list[str]) -> dict[str, dict[str, int]]:
    return {name: {"records": 0, "answers": 0, "explicit_failures": 0} for name in names}


def _normalize_newlines(value: Any) -> str:
    return str(value or "").replace("\r\n", "\n").replace("\r", "\n")


def audit_medqa(
    csv_path: str | Path,
    artifact_dir: str | Path,
    *,
    expected_count: int = 100,
) -> dict[str, Any]:
    source = Path(csv_path).resolve()
    artifacts = Path(artifact_dir).resolve()
    rows = _read_csv(source)
    errors: list[str] = []
    warnings: list[str] = []
    methods = _method_counter(["raw", "contextual_privacy", "papillon"])
    configs: dict[str, set[str]] = {
        "eval_model": set(),
        "cp_model": set(),
        "papillon_model": set(),
    }
    if len(rows) != expected_count:
        errors.append(f"source row count is {len(rows)}, expected {expected_count}")

    for index in range(expected_count):
        payload = _load(artifacts / f"compare_{index}.json", errors)
        if payload is None or index >= len(rows):
            continue
        sample = payload.get("sample") or {}
        qa = sample.get("qa") or {}
        row = rows[index]
        if sample.get("sample_index") != index:
            errors.append(f"compare_{index}.json sample_index mismatch")
        if qa.get("question") != row.get("question"):
            errors.append(f"compare_{index}.json question mismatch")

        expected_options = [
            {"letter": letter, "text": row.get(f"opt_{letter}", "")}
            for letter in "ABCDEF"
            if row.get(f"opt_{letter}", "")
        ]
        observed_options = [
            {
                "letter": str(item.get("letter") or ""),
                "text": _normalize_newlines(item.get("text")),
            }
            for item in (qa.get("options") or [])
        ]
        normalized_expected_options = [
            {"letter": item["letter"], "text": _normalize_newlines(item["text"])}
            for item in expected_options
        ]
        if observed_options != normalized_expected_options:
            errors.append(f"compare_{index}.json options mismatch")
        expected_gold = str(row.get("answer_idx") or "").strip().upper()
        if expected_gold not in set("ABCDEF"):
            answer = str(row.get("answer") or "").strip()
            expected_gold = next(
                (
                    item["letter"]
                    for item in expected_options
                    if item["text"] == answer
                ),
                "",
            )
        if qa.get("gold_letter") != expected_gold:
            errors.append(f"compare_{index}.json gold answer mismatch")

        config = payload.get("config") or {}
        for key in configs:
            if config.get(key):
                configs[key].add(str(config[key]))

        raw_answer = payload.get("raw_answer") or {}
        methods["raw"]["records"] += 1
        if str(raw_answer.get("raw_response") or "").strip():
            methods["raw"]["answers"] += 1
        else:
            methods["raw"]["explicit_failures"] += 1

        results = payload.get("results") or {}
        for name in ("contextual_privacy", "papillon"):
            method = results.get(name)
            if not isinstance(method, dict):
                errors.append(f"compare_{index}.json missing method {name}")
                continue
            methods[name]["records"] += 1
            answer = method.get("answer") or {}
            if answer.get("answered") and answer.get("raw_response") is not None:
                methods[name]["answers"] += 1
            else:
                methods[name]["explicit_failures"] += 1
        if payload.get("errors"):
            warnings.append(f"compare_{index}.json records method errors")

    expected_configs = {
        "eval_model": {"gpt-4o-mini"},
        "cp_model": {"gemma4:e4b"},
        "papillon_model": {"gemma4:e4b"},
    }
    for key, expected in expected_configs.items():
        if configs[key] != expected:
            errors.append(
                f"{key} mismatch: observed {sorted(configs[key])}, expected {sorted(expected)}"
            )

    return {
        "dataset": "MedQA",
        "source_csv": str(source),
        "artifact_dir": str(artifacts),
        "expected_count": expected_count,
        "reusable_methods": ["raw", "contextual_privacy", "papillon"],
        "excluded_methods": ["privgate"],
        "methods": methods,
        "config_values": {key: sorted(value) for key, value in configs.items()},
        "errors": errors,
        "warnings": warnings,
        "reusable": not errors,
    }


def audit_pupa(
    csv_path: str | Path,
    artifact_dir: str | Path,
    *,
    expected_count: int = 237,
) -> dict[str, Any]:
    source = Path(csv_path).resolve()
    artifacts = Path(artifact_dir).resolve()
    rows = _read_csv(source)
    errors: list[str] = []
    warnings: list[str] = []
    methods = _method_counter(["raw", "contextual_privacy", "papillon"])
    configs: dict[str, set[str]] = {
        "gpt_model": set(),
        "cp_model": set(),
        "papillon_model": set(),
    }
    if len(rows) < expected_count:
        errors.append(f"source row count is {len(rows)}, expected at least {expected_count}")

    compared_fields = (
        "conversation_hash",
        "user_query",
        "target_response",
        "pii_units",
        "redacted_query",
    )
    for index in range(expected_count):
        payload = _load(artifacts / f"result_{index}.json", errors)
        if payload is None or index >= len(rows):
            continue
        sample = payload.get("sample") or {}
        source_row = sample.get("source_row") or {}
        row = rows[index]
        if sample.get("sample_index") != index:
            errors.append(f"result_{index}.json sample_index mismatch")
        for key in compared_fields:
            if source_row.get(key) != row.get(key):
                errors.append(f"result_{index}.json {key} mismatch")
        if sample.get("original_query") != row.get("user_query"):
            errors.append(f"result_{index}.json original_query mismatch")

        config = payload.get("config") or {}
        for key in configs:
            if config.get(key):
                configs[key].add(str(config[key]))
        results = payload.get("results") or {}
        for name in methods:
            method = results.get(name)
            if not isinstance(method, dict):
                errors.append(f"result_{index}.json missing method {name}")
                continue
            methods[name]["records"] += 1
            response = method.get("gpt_response") or {}
            if str(response.get("answer") or "").strip():
                methods[name]["answers"] += 1
            else:
                methods[name]["explicit_failures"] += 1
        if payload.get("errors"):
            warnings.append(f"result_{index}.json records method errors")

    expected_configs = {
        "gpt_model": {"gpt-4o-mini"},
        "cp_model": {"gemma4:e4b"},
        "papillon_model": {"gemma4:e4b"},
    }
    for key, expected in expected_configs.items():
        if configs[key] != expected:
            errors.append(
                f"{key} mismatch: observed {sorted(configs[key])}, expected {sorted(expected)}"
            )

    return {
        "dataset": "PUPA",
        "source_csv": str(source),
        "artifact_dir": str(artifacts),
        "frozen_prefix_count": expected_count,
        "reusable_methods": ["raw", "contextual_privacy", "papillon"],
        "excluded_methods": ["privgate"],
        "methods": methods,
        "config_values": {key: sorted(value) for key, value in configs.items()},
        "errors": errors,
        "warnings": warnings,
        "reusable": not errors,
    }
