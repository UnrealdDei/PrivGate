from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from privgate.config import Config
from privgate.experiments.rq3_accumulation import (
    OpenAIChatClient,
    run_long_session,
    summarize_long_records,
)
from privgate.experiments.rq3_closed_loop import append_jsonl
from privgate.stages.related_selector import RelatedSelector
from privgate.stages.risk_assessor import RiskAssessor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the RQ3 long-session stress test.")
    parser.add_argument(
        "--catalog",
        type=Path,
        default=Path("configs/rq3_long_session_workspaces.json"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs/rq3-long-session-stress-v1"),
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=Path(".env"),
    )
    parser.add_argument("--workspace-id", action="append")
    parser.add_argument("--remote-model", default="gpt-5.4")
    parser.add_argument("--local-model", default="gemma4:e4b")
    parser.add_argument("--profile", default="P0")
    parser.add_argument("--max-turns", type=int, default=40)
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    return parser.parse_args()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _command_output(*command: str) -> str:
    try:
        return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        return f"unavailable: {exc}"


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _load_latest(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    latest: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            latest[str(record["workspace_id"])] = record
    return list(latest.values())


def _flatten_turns(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for record in records:
        for turn in record.get("turns", []):
            paired = turn.get("paired_decision", {})
            rows.append(
                {
                    "workspace_id": record.get("workspace_id"),
                    "turn_index": turn.get("turn_index"),
                    "goal_index": turn.get("goal_index"),
                    "policy_block": turn.get("policy_block"),
                    "block_source": turn.get("block_source"),
                    "stateful_trigger": paired.get("stateful_trigger"),
                    "stateless_block": paired.get("stateless_block"),
                    "stateless_trigger": paired.get("stateless_trigger"),
                    "stateful_risk_i": paired.get("stateful_risk_i"),
                    "stateful_risk_h": paired.get("stateful_risk_h"),
                    "stateless_risk_i": paired.get("stateless_risk_i"),
                    "stateless_risk_h": paired.get("stateless_risk_h"),
                    "history_ledger_entries": len(
                        (turn.get("privgate", {}).get("ledger_after_turn") or [])
                    ),
                }
            )
    return rows


def _write_turn_csv(path: Path, records: list[dict[str, Any]]) -> None:
    rows = _flatten_turns(records)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _available_ollama_models(base_url: str) -> list[str]:
    from ollama import Client

    response = Client(host=base_url).list()
    return sorted(
        str(getattr(model, "model", "") or "")
        for model in getattr(response, "models", [])
        if getattr(model, "model", "")
    )


def _select_workspaces(catalog: list[dict[str, Any]], ids: list[str] | None) -> list[dict[str, Any]]:
    if not ids:
        return catalog
    wanted = set(ids)
    selected = [row for row in catalog if str(row.get("workspace_id")) in wanted]
    missing = wanted - {str(row.get("workspace_id")) for row in selected}
    if missing:
        raise ValueError(f"unknown workspace ids: {sorted(missing)}")
    return selected


def main() -> int:
    args = parse_args()
    catalog_path = args.catalog.resolve()
    output_dir = args.output_dir.resolve()
    records_path = output_dir / "workspace_records.jsonl"
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    if not isinstance(catalog, list) or len(catalog) != 5:
        raise ValueError("the frozen long-session catalog must contain exactly five workspaces")
    selected = _select_workspaces(catalog, args.workspace_id)

    if args.summarize_only:
        records = [
            record
            for record in _load_latest(records_path)
            if record.get("workspace_id") in {row["workspace_id"] for row in selected}
        ]
        summary = summarize_long_records(records)
        _write_json(output_dir / "summary.json", summary)
        _write_turn_csv(output_dir / "turn_pair_audit.csv", records)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    env_path = args.env_file.resolve()
    load_dotenv(env_path, override=False)
    remote_base = str(os.getenv("OPENAI_BASE_URL") or "").strip()
    remote_key = str(os.getenv("OPENAI_API_KEY") or "").strip()
    ollama_base = str(os.getenv("PRIVGATE_OLLAMA_BASE_URL") or "http://localhost:11434").strip()
    if not remote_base or not remote_key:
        raise RuntimeError(f"remote API configuration is missing in {env_path}")
    available_models = _available_ollama_models(ollama_base)
    if args.local_model not in available_models:
        raise RuntimeError(
            f"local model {args.local_model!r} is unavailable at {ollama_base}; available models: {available_models}"
        )
    if args.validate_only:
        print(
            json.dumps(
                {
                    "selected_workspaces": [row["workspace_id"] for row in selected],
                    "remote_model": args.remote_model,
                    "local_model": args.local_model,
                    "remote_configuration_present": True,
                    "local_model_available": True,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    from privgate.pipeline.service import PrivGateService

    output_dir.mkdir(parents=True, exist_ok=True)
    frozen_catalog_path = output_dir / "frozen_workspaces.json"
    _write_json(frozen_catalog_path, catalog)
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
    assessor = service.risk_assessor
    selector = RelatedSelector(config, assessor)
    profile = assessor.get_profile(args.profile)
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
    _write_json(
        output_dir / "run_manifest.json",
        {
            "experiment": "RQ3-long-session-stateful-stateless-v1",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "catalog": {"path": str(catalog_path), "sha256": _sha256(catalog_path)},
            "frozen_catalog": {
                "path": str(frozen_catalog_path),
                "sha256": _sha256(frozen_catalog_path),
            },
            "selected_workspace_ids": [row["workspace_id"] for row in selected],
            "protocol": {
                "remote_roles": ["user_simulator", "service_model"],
                "remote_model": args.remote_model,
                "local_model": args.local_model,
                "profile": args.profile,
                "tau_I": profile.tau_I,
                "tau_H": profile.tau_H,
                "same_request_paired_replay": True,
                "stateful_path_controls_service_visibility": True,
                "technical_turn_cap": args.max_turns,
                "agenda_items_per_workspace": sorted(
                    {len(row["goals"]) for row in selected}
                ),
                "minimum_released_turns_without_policy_block": min(
                    len(row["goals"]) for row in selected
                ),
                "scenario_specific_tuning": False,
            },
            "environment": {
                "ollama_base_url": ollama_base,
                "remote_api_base": remote_base,
                "env_file": str(env_path),
                "git_commit": _command_output("git", "rev-parse", "HEAD"),
                "git_status": _command_output("git", "status", "--short"),
                "ollama_version": _command_output("ollama", "--version"),
            },
        },
    )

    completed = {
        str(record["workspace_id"])
        for record in _load_latest(records_path)
        if record.get("status") == "completed"
    }
    for index, workspace in enumerate(selected, 1):
        workspace_id = str(workspace["workspace_id"])
        if workspace_id in completed:
            print(f"[RQ3-long] skip completed {index}/{len(selected)} {workspace_id}")
            continue
        print(f"[RQ3-long] run {index}/{len(selected)} {workspace_id}", flush=True)
        record = run_long_session(
            workspace,
            privgate=service,
            user_client=user_client,
            service_client=service_client,
            selector=selector,
            profile_name=args.profile,
            tau_i=profile.tau_I,
            tau_h=profile.tau_H,
            max_turns=args.max_turns,
        )
        append_jsonl(records_path, record)
        records = [
            row
            for row in _load_latest(records_path)
            if row.get("workspace_id") in {item["workspace_id"] for item in selected}
        ]
        summary = summarize_long_records(records)
        _write_json(output_dir / "summary.json", summary)
        _write_turn_csv(output_dir / "turn_pair_audit.csv", records)
        print(
            f"[RQ3-long] {workspace_id}: {record['outcome']}, turns={record['num_turns']}, "
            f"stateful_blocks={sum(bool(turn.get('policy_block')) for turn in record['turns'])}, "
            f"history_blocks={sum(turn.get('block_source') == 'history_dependent' for turn in record['turns'])}",
            flush=True,
        )

    records = [
        row
        for row in _load_latest(records_path)
        if row.get("workspace_id") in {item["workspace_id"] for item in selected}
    ]
    summary = summarize_long_records(records)
    _write_json(output_dir / "summary.json", summary)
    _write_turn_csv(output_dir / "turn_pair_audit.csv", records)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
