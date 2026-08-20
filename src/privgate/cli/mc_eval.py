"""多项选择题实验 CLI。"""

from __future__ import annotations

import argparse

from ..config import Config
from ..experiments.eval_runner import run_mc_eval



def build_parser() -> argparse.ArgumentParser:
    """构建命令行参数。"""
    parser = argparse.ArgumentParser(description="使用新版 PRIVGATE 跑 MedQA / 通用选择题实验")
    parser.add_argument("--csv", required=True, help="统一格式 CSV 路径")
    parser.add_argument("--task-name", default="medqa", help="任务名，仅用于输出目录和报告标记")
    parser.add_argument("--outdir", default=None, help="输出目录；不填则自动生成")
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 条")
    parser.add_argument("--offset", type=int, default=0, help="从第几条开始跑")
    parser.add_argument("--random", action="store_true", help="随机抽样后再跑")
    parser.add_argument("--seed", type=int, default=None, help="随机种子")
    cfg = Config()
    parser.add_argument("--protect-model", default=cfg.model, help="PRIVGATE 保护模型")
    parser.add_argument("--profile", default=cfg.profile, help="PRIVGATE 隐私配置档位")
    parser.add_argument("--ollama-base-url", default=cfg.ollama_base_url, help="本地 Ollama 地址（用于保护阶段）")
    parser.add_argument("--protect-api-base", default=None, help="PRIVGATE 保护阶段使用 OpenAI 兼容接口的地址")
    parser.add_argument("--protect-api-key", default=None, help="PRIVGATE 保护阶段使用 OpenAI 兼容接口的 API Key")
    parser.add_argument("--eval-model", default=None, help="答题模型；默认与保护模型相同")
    parser.add_argument("--eval-api-base", default=None, help="若提供，则改用 OpenAI 兼容接口答题")
    parser.add_argument("--eval-api-key", default=None, help="OpenAI 兼容接口的 API Key")
    parser.add_argument("--eval-timeout-s", type=int, default=300, help="答题模型超时秒数")
    parser.add_argument("--eval-api-max-retries", type=int, default=3, help="OpenAI 兼容接口最大重试次数")
    parser.add_argument("--eval-api-retry-delay", type=float, default=2.0, help="OpenAI 兼容接口初始重试等待")
    parser.add_argument("--skip-baseline", action="store_true", help="不跑原题 baseline，只跑保护后版本")
    parser.add_argument("--skip-answering", action="store_true", help="只跑 PRIVGATE，不让答题模型作答")
    parser.add_argument("--skip-stats", action="store_true", help="运行结束后不自动聚合统计")
    parser.add_argument("--show-progress", action="store_true", help="打印进度")
    parser.add_argument("--fail-fast", action="store_true", help="出现错误时立即停止")
    return parser



def main() -> None:
    """CLI 入口。"""
    args = build_parser().parse_args()
    run_dir = run_mc_eval(
        csv_path=args.csv,
        task_name=args.task_name,
        outdir=args.outdir,
        limit=args.limit,
        offset=args.offset,
        random_mode=args.random,
        seed=args.seed,
        protect_model=args.protect_model,
        profile=args.profile,
        ollama_base_url=args.ollama_base_url,
        protect_api_base=args.protect_api_base,
        protect_api_key=args.protect_api_key,
        eval_model=args.eval_model,
        eval_api_base=args.eval_api_base,
        eval_api_key=args.eval_api_key,
        eval_timeout_s=args.eval_timeout_s,
        eval_api_max_retries=args.eval_api_max_retries,
        eval_api_retry_delay=args.eval_api_retry_delay,
        skip_baseline=args.skip_baseline,
        skip_answering=args.skip_answering,
        build_stats=not args.skip_stats,
        show_progress=args.show_progress,
        fail_fast=args.fail_fast,
    )
    print(f"[完成] 输出目录：{run_dir}")


if __name__ == "__main__":
    main()
