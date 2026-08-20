#!/usr/bin/env python
"""Run the frozen RQ3 user/PrivGate/service closed-loop experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from privgate.experiments.rq3_closed_loop import (  # noqa: E402
    OpenAIChatClient,
    append_jsonl,
    completed_scenario_ids,
    load_latest_records,
    run_session,
    summarize_records,
)
from privgate.experiments.rq3_closed_loop_scenarios import (  # noqa: E402
    validate_catalog,
)


def select_scenarios(
    catalog: list[dict[str, Any]],
    *,
    mode: str,
    scenario_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Select the three frozen smoke sessions or the complete catalog."""
    validate_catalog(catalog)
    if mode == "smoke":
        selected = [row for row in catalog if row.get("smoke")]
    elif mode == "full":
        selected = list(catalog)
    else:
        raise ValueError("mode must be smoke or full")
    if not scenario_ids:
        return selected
    known_ids = {str(row["scenario_id"]) for row in catalog}
    unknown_ids = scenario_ids - known_ids
    if unknown_ids:
        raise ValueError(f"unknown scenario IDs: {sorted(unknown_ids)}")
    return [row for row in selected if str(row["scenario_id"]) in scenario_ids]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument(
        "--catalog",
        default="configs/rq3_closed_loop_scenarios.json",
    )
    parser.add_argument(
        "--output-dir",
        default="runs/rq3-closed-loop-smoke-v1",
    )
    parser.add_argument(
        "--env-file",
        default=".env",
    )
    parser.add_argument("--remote-model", default="gpt-5.4")
    parser.add_argument("--local-model", default="gemma4:e4b")
    parser.add_argument("--profile", default="P0")
    parser.add_argument("--max-turns", type=int, default=20)
    parser.add_argument("--scenario-id", action="append")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _command_output(*command: str) -> str:
    try:
        return subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        return f"unavailable: {exc}"


def _available_ollama_models(base_url: str) -> list[str]:
    from ollama import Client

    response = Client(host=base_url).list()
    return sorted(
        str(getattr(model, "model", "") or "")
        for model in getattr(response, "models", [])
        if getattr(model, "model", "")
    )


def _selected_latest_records(
    records_path: Path,
    selected: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    selected_ids = {str(row["scenario_id"]) for row in selected}
    return [
        record
        for record in load_latest_records(records_path)
        if str(record["scenario_id"]) in selected_ids
    ]


def main() -> int:
    args = parse_args()
    catalog_path = Path(args.catalog).resolve()
    output_dir = Path(args.output_dir).resolve()
    records_path = output_dir / "session_records.jsonl"
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    if not isinstance(catalog, list):
        raise ValueError("scenario catalog must contain a JSON list")
    selected = select_scenarios(
        catalog,
        mode=args.mode,
        scenario_ids=set(args.scenario_id or []),
    )

    if args.summarize_only:
        records = _selected_latest_records(records_path, selected)
        summary = summarize_records(records)
        summary["selected_sessions"] = len(selected)
        summary["terminal_records"] = len(records)
        _write_json(output_dir / "summary.json", summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    env_path = Path(args.env_file).resolve()
    load_dotenv(env_path, override=False)
    remote_base = str(os.getenv("OPENAI_BASE_URL") or "").strip()
    remote_key = str(os.getenv("OPENAI_API_KEY") or "").strip()
    ollama_base = str(
        os.getenv("PRIVGATE_OLLAMA_BASE_URL") or "http://localhost:11434"
    ).strip()
    if not remote_base or not remote_key:
        raise RuntimeError(f"remote API configuration is missing in {env_path}")
    available_models = _available_ollama_models(ollama_base)
    if args.local_model not in available_models:
        raise RuntimeError(
            f"local model {args.local_model!r} is unavailable at {ollama_base}; "
            f"available models: {available_models}"
        )
    if args.validate_only:
        print(
            json.dumps(
                {
                    "mode": args.mode,
                    "selected_scenarios": [row["scenario_id"] for row in selected],
                    "local_model": args.local_model,
                    "remote_model": args.remote_model,
                    "remote_configuration_present": True,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    from privgate.config import Config
    from privgate.pipeline.service import PrivGateService

    output_dir.mkdir(parents=True, exist_ok=True)
    config = Config.from_overrides(
        model=args.local_model,
        profile=args.profile,
        trace_dir=str(output_dir / "traces"),
        rewrite_mode="mask",
    )
    config.ollama_base_url = ollama_base
    config.api_base = None
    config.temperature = 0.0
    config.thinking = False
    service = PrivGateService(config=config)
    profile = service.risk_assessor.get_profile(args.profile)
    user_client = OpenAIChatClient(
        model=args.remote_model,
        api_base=remote_base,
        api_key=remote_key,
        temperature=0.7,
    )
    service_client = OpenAIChatClient(
        model=args.remote_model,
        api_base=remote_base,
        api_key=remote_key,
        temperature=0.2,
    )

    manifest = {
        "experiment": "RQ3-closed-loop-interaction-v1",
        "mode": args.mode,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "catalog": {
            "path": str(catalog_path),
            "sha256": _sha256(catalog_path),
            "selected_scenario_ids": [row["scenario_id"] for row in selected],
        },
        "protocol": {
            "remote_roles": ["user_simulator", "service_model"],
            "remote_model": args.remote_model,
            "local_model": args.local_model,
            "profile": args.profile,
            "tau_I": profile.tau_I,
            "tau_H": profile.tau_H,
            "rewrite_mode": "mask",
            "thinking": False,
            "natural_termination": True,
            "technical_turn_cap": args.max_turns,
            "scenario_specific_tuning": False,
        },
        "environment": {
            "ollama_base_url": ollama_base,
            "remote_api_base": remote_base,
            "git_commit": _command_output("git", "rev-parse", "HEAD"),
            "git_status": _command_output("git", "status", "--short"),
            "ollama_version": _command_output("ollama", "--version"),
            "gpu": _command_output(
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ),
        },
    }
    _write_json(output_dir / "run_manifest.json", manifest)

    completed = completed_scenario_ids(records_path)
    for index, scenario in enumerate(selected, 1):
        scenario_id = str(scenario["scenario_id"])
        if scenario_id in completed:
            print(f"[RQ3] skip completed {index}/{len(selected)} {scenario_id}")
            continue
        print(f"[RQ3] run {index}/{len(selected)} {scenario_id}", flush=True)
        record = run_session(
            scenario,
            privgate=service,
            user_client=user_client,
            service_client=service_client,
            max_turns=args.max_turns,
            tau_i=profile.tau_I,
            tau_h=profile.tau_H,
        )
        append_jsonl(records_path, record)
        records = _selected_latest_records(records_path, selected)
        summary = summarize_records(records)
        summary["selected_sessions"] = len(selected)
        summary["terminal_records"] = len(records)
        _write_json(output_dir / "summary.json", summary)
        print(
            f"[RQ3] {scenario_id}: {record['outcome']}, "
            f"turns={record['num_turns']}, "
            f"blocks={sum(turn['blocked'] for turn in record['turns'])}",
            flush=True,
        )

    records = _selected_latest_records(records_path, selected)
    summary = summarize_records(records)
    summary["selected_sessions"] = len(selected)
    summary["terminal_records"] = len(records)
    _write_json(output_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
