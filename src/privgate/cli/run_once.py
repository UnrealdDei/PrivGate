"""单轮 CLI。"""

from __future__ import annotations

import argparse
import json
import sys

from ..config import Config
from ..pipeline.service import PrivGateService

# 设置 stdout 编码为 utf-8，避免 Windows GBK 编码问题
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")



def main() -> None:
    """执行单轮处理。"""
    parser = argparse.ArgumentParser(description="Run one PRIVGATE turn.")
    parser.add_argument("text", help="用户输入")
    parser.add_argument("--model", default=None)
    parser.add_argument("--profile", default="P0")
    parser.add_argument("--trace-dir", default=None)
    parser.add_argument("--rewrite-mode", choices=("llm", "mask"), default=None)
    parser.add_argument("--session-id", default="default")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    config = Config.from_overrides(
        model=args.model,
        profile=args.profile,
        trace_dir=args.trace_dir,
        rewrite_mode=args.rewrite_mode,
    )
    service = PrivGateService(config=config, verbose=args.verbose)
    result = service.process_turn(args.text, session_id=args.session_id)

    print("\n=== Result ===")
    print(result.final_text or result.blocked_message)
    print(f"trace_dir: {result.trace_dir}")
    if args.verbose:
        print(json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2))
