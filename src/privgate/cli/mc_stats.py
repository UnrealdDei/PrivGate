"""对已有原始实验结果重新聚合统计。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..experiments.stats import build_stats_bundle, load_jsonl, write_stats_bundle



def build_parser() -> argparse.ArgumentParser:
    """构建命令行参数。"""
    parser = argparse.ArgumentParser(description="从 PRIVGATE 原始结果重新生成统计文件")
    parser.add_argument("--run-dir", required=True, help="一次实验输出目录，目录下应包含 raw/records.jsonl")
    return parser



def main() -> None:
    """CLI 入口。"""
    args = build_parser().parse_args()
    run_dir = Path(args.run_dir).expanduser().resolve()
    raw_jsonl = run_dir / "raw" / "records.jsonl"
    if not raw_jsonl.is_file():
        raise FileNotFoundError(f"未找到原始结果文件：{raw_jsonl}")

    manifest_path = run_dir / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}

    records = load_jsonl(raw_jsonl)
    summary, tables = build_stats_bundle(records, manifest=manifest)
    stats_dir = write_stats_bundle(run_dir, summary=summary, tables=tables)
    print(f"[完成] 已生成统计目录：{stats_dir}")


if __name__ == "__main__":
    main()
