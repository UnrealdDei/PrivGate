"""多轮 CLI。"""

from __future__ import annotations

import argparse

from ..config import Config
from ..pipeline.service import PrivGateService


def main() -> None:
    """执行交互式多轮会话。"""
    parser = argparse.ArgumentParser(description="Interactive PRIVGATE session chat.")
    parser.add_argument("--model", default=None)
    parser.add_argument("--profile", default="P0")
    parser.add_argument("--trace-dir", default=None)
    parser.add_argument("--rewrite-mode", choices=("llm", "mask"), default=None)
    parser.add_argument("--session-id", default="default")
    args = parser.parse_args()

    config = Config.from_overrides(
        model=args.model,
        profile=args.profile,
        trace_dir=args.trace_dir,
        rewrite_mode=args.rewrite_mode,
    )
    service = PrivGateService(config=config)

    print("Interactive mode. Type 'exit' to quit.")
    while True:
        text = input("> ").strip()
        if not text:
            continue
        if text.lower() in {"exit", "quit"}:
            break
        result = service.process_turn(text, session_id=args.session_id)
        print("\n=== Result ===")
        print(result.final_text or result.blocked_message)
        print(f"trace_dir: {result.trace_dir}\n")
