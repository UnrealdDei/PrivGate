"""批量测试不同隐私配置档位的实验脚本。"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from ..config import Config
from ..models import SessionState, TurnResult
from ..pipeline.service import PrivGateService
from .evaluators import OllamaAnswerEvaluator, OpenAICompatAnswerEvaluator
from .mc_dataset import (
    ensure_outdir,
    format_question_and_options,
    gold_letter_from_row,
    load_unified_mc_rows,
    make_mc_prompt,
    parse_answer_letter,
    select_rows,
)
from .stats import build_stats_bundle, write_flat_csv, write_jsonl, write_stats_bundle


def run_profile_batch(
    *,
    csv_path: str,
    task_name: str = "medqa",
    outdir: Optional[str] = None,
    limit: Optional[int] = None,
    offset: int = 0,
    random_mode: bool = False,
    seed: Optional[int] = None,
    protect_model: str = "gemma4:e4b",
    profiles: List[str] = ("P0",),
    ollama_base_url: str = "http://localhost:11434",
    protect_api_base: Optional[str] = None,
    protect_api_key: Optional[str] = None,
    eval_model: Optional[str] = None,
    eval_api_base: Optional[str] = None,
    eval_api_key: Optional[str] = None,
    eval_timeout_s: int = 300,
    skip_baseline: bool = False,
    show_progress: bool = False,
) -> Path:
    """批量测试多个隐私配置档位，复用 baseline 答案。"""
    from ..config import Config as Cfg
    cfg = Cfg()
    if eval_model is None and cfg.eval_model:
        eval_model = cfg.eval_model
    if eval_api_base is None and cfg.eval_api_base:
        eval_api_base = cfg.eval_api_base
    if eval_api_key is None and cfg.eval_api_key:
        eval_api_key = cfg.eval_api_key

    rows = load_unified_mc_rows(csv_path)
    selected_rows = select_rows(rows, offset=offset, limit=limit, random_mode=random_mode, seed=seed)
    if not selected_rows:
        raise ValueError("筛选后没有可运行样本。")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    batch_dir = ensure_outdir(
        Path(outdir or "runs") / f"{task_name}_profile_batch_{timestamp}"
    )

    # 构建 evaluator
    evaluator = None
    if eval_api_base:
        if not eval_api_key:
            raise ValueError("使用 --eval-api-base 时必须提供 --eval-api-key。")
        evaluator = OpenAICompatAnswerEvaluator(
            model=eval_model,
            api_base=eval_api_base,
            api_key=eval_api_key,
            timeout_s=eval_timeout_s,
        )
    else:
        evaluator = OllamaAnswerEvaluator(
            model=eval_model or protect_model,
            base_url=ollama_base_url,
            timeout_s=eval_timeout_s,
        )

    # 第一阶段：跑 baseline（只跑一次）
    baseline_results: List[Dict[str, Any]] = []
    if not skip_baseline:
        if show_progress:
            print(f"[阶段 1/2] 跑 Baseline（{len(selected_rows)} 条）...")
        baseline_dir = ensure_outdir(batch_dir / "baseline")
        for index, row in enumerate(selected_rows, start=1):
            if show_progress:
                print(f"  [{index}/{len(selected_rows)}] Baseline 答题...")
            try:
                result = _run_baseline(row, evaluator, index)
                baseline_results.append(result)
            except Exception as exc:
                baseline_results.append(_error_record(row, index, "baseline", str(exc)))

        # 保存 baseline 结果
        write_jsonl(baseline_results, baseline_dir / "records.jsonl")
        if show_progress:
            print(f"[完成] Baseline 结果：{baseline_dir / 'records.jsonl'}")

    # 第二阶段：为每个 profile 跑 PRIVGATE
    profile_results: Dict[str, List[Dict]] = {}
    for profile in profiles:
        if show_progress:
            print(f"[阶段 2/2] 跑 Profile {profile}（{len(selected_rows)} 条）...")

        profile_dir = ensure_outdir(batch_dir / f"profile_{profile}")
        profile_records: List[Dict] = []

        for index, (row, baseline_rec) in enumerate(zip(selected_rows, baseline_results), start=1):
            if show_progress:
                print(f"  [{index}/{len(selected_rows)}] Profile {profile}...")

            try:
                record = _run_profile(
                    row=row,
                    sample_index=index,
                    task_name=task_name,
                    profile=profile,
                    protect_model=protect_model,
                    ollama_base_url=ollama_base_url,
                    protect_api_base=protect_api_base,
                    protect_api_key=protect_api_key,
                    evaluator=evaluator,
                    baseline_answer=baseline_rec.get("pred_letter") if baseline_rec else None,
                    traces_dir=profile_dir / "traces",
                )
                profile_records.append(record)
            except Exception as exc:
                profile_records.append(_error_record(row, index, f"profile_{profile}", str(exc)))

        profile_results[profile] = profile_records

        # 保存该 profile 的结果
        write_jsonl(profile_records, profile_dir / "records.jsonl")
        write_flat_csv(profile_records, profile_dir / "records_flat.csv")

        # 生成统计
        manifest = {
            "profile": profile,
            "protect_model": protect_model,
            "eval_model": eval_model or protect_model,
            "sample_count": len(profile_records),
        }
        summary, tables = build_stats_bundle(profile_records, manifest=manifest)
        stats_dir = ensure_outdir(profile_dir / "stats")
        write_stats_bundle(stats_dir, summary=summary, tables=tables)

        if show_progress:
            print(f"[完成] Profile {profile} 结果：{profile_dir}")

    # 生成对比报告
    comparison = _build_comparison(profiles, profile_results, baseline_results)
    comparison_file = batch_dir / "comparison.json"
    comparison_file.write_text(json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8")

    if show_progress:
        print(f"\n[完成] 批量实验目录：{batch_dir}")
        print(f"[完成] 对比报告：{comparison_file}")

    return batch_dir


def _run_baseline(row: Mapping, evaluator, sample_index: int) -> Dict:
    """运行单条 baseline。"""
    question, options = format_question_and_options(dict(row))
    gold_letter, gold_text = gold_letter_from_row(dict(row), options)

    prompt = make_mc_prompt(question, options)
    raw_response, latency = evaluator.answer(prompt)
    pred_letter, raw_text = parse_answer_letter(raw_response, options)

    return {
        "sample_index": sample_index,
        "sample_id": str(row.get("sample_id") or row.get("id") or sample_index),
        "question": question,
        "gold_letter": gold_letter,
        "gold_text": gold_text,
        "pred_letter": pred_letter,
        "raw_response": raw_text,
        "correct": 1 if pred_letter == gold_letter else 0,
        "latency_s": round(latency, 6),
        "error": None,
    }


def _run_profile(
    *,
    row: Mapping,
    sample_index: int,
    task_name: str,
    profile: str,
    protect_model: str,
    ollama_base_url: str,
    protect_api_base: Optional[str],
    protect_api_key: Optional[str],
    evaluator,
    baseline_answer: Optional[str],
    traces_dir: Path,
) -> Dict:
    """运行单条样本的 PRIVGATE 保护。"""
    question, options = format_question_and_options(dict(row))
    gold_letter, gold_text = gold_letter_from_row(dict(row), options)

    # 创建 PRIVGATE 服务
    config = Config.from_overrides(
        model=protect_model,
        profile=profile,
        trace_dir=str(traces_dir),
        api_base=protect_api_base,
        api_key=protect_api_key,
    )
    service = PrivGateService(config=config)

    # 运行 PRIVGATE
    started = time.perf_counter()
    result = service.process_turn(question, session_id=f"sample_{sample_index}", session_state=SessionState())
    privgate_latency = time.perf_counter() - started

    # 答题（使用 protected 后的题目）
    protected_prompt = make_mc_prompt(result.final_text, options)
    raw_response, eval_latency = evaluator.answer(protected_prompt)
    pred_letter, raw_text = parse_answer_letter(raw_response, options)

    derived = _derive_item_groups(result)
    risk_all = service.risk_assessor.assess(result.atomic_items, profile_name=profile)

    return {
        "sample_index": sample_index,
        "sample_id": str(row.get("sample_id") or row.get("id") or sample_index),
        "dataset": {"task_name": task_name},
        "qa": {
            "question": question,
            "options": [{"letter": l, "text": t} for l, t in options],
            "gold_letter": gold_letter,
            "gold_text": gold_text,
        },
        "baseline": {
            "enabled": False,
            "answered": baseline_answer is not None,
            "pred_letter": baseline_answer,
            "correct": 1 if baseline_answer == gold_letter else 0 if baseline_answer else 0,
        },
        "privgate": {
            "profile": profile,
            "conflict": result.conflict,
            "final_text": result.final_text,
            "latency_s": round(privgate_latency, 6),
            "atomic_items_count": len(result.atomic_items),
            "must_count": len(result.must_items),
            "related_selected_count": len(result.selected_related_items),
            "deleted_count": len(derived["deleted_items_all"]),
            "risk_all": risk_all.model_dump(mode="json"),
            "risk_with_must": result.risk_with_must.model_dump(mode="json"),
            "risk_after": result.risk_after_selection.model_dump(mode="json"),
        },
        "protected_eval": {
            "enabled": True,
            "pred_letter": pred_letter,
            "correct": 1 if pred_letter == gold_letter else 0,
            "latency_s": round(eval_latency, 6),
        },
        "counts": {
            "atomic_items_total": len(result.atomic_items),
            "must_count": len(result.must_items),
            "related_selected_count": len(result.selected_related_items),
            "deleted_count": len(derived["deleted_items_all"]),
            "input_chars": len(question),
            "output_chars": len(result.final_text),
        },
        "source_row": dict(row),
    }


def _derive_item_groups(result: TurnResult) -> Dict[str, List]:
    """派生不同桶的原子项列表。"""
    selected_ids = {item.atomic_id for item in result.selected_related_items}
    all_related = [item for item in result.atomic_items if item.relevance == "RELATED"]
    deleted_related = [item for item in all_related if item.atomic_id not in selected_ids]
    irrelevant = [item for item in result.atomic_items if item.relevance == "IRRELEVANT"]
    deleted_all = deleted_related + irrelevant
    kept = result.must_items + result.selected_related_items
    return {
        "all_related_items": all_related,
        "selected_related_items": list(result.selected_related_items),
        "deleted_related_items": deleted_related,
        "irrelevant_items": irrelevant,
        "deleted_items_all": deleted_all,
        "kept_items_all": kept,
    }


def _error_record(row: Mapping, sample_index: int, stage: str, error: str) -> Dict:
    """创建错误记录。"""
    question, options = format_question_and_options(dict(row))
    gold_letter, _ = gold_letter_from_row(dict(row), options)
    return {
        "sample_index": sample_index,
        "sample_id": str(row.get("sample_id") or row.get("id") or sample_index),
        "question": question,
        "gold_letter": gold_letter,
        "pred_letter": None,
        "correct": 0,
        "error": error,
        f"{stage}_error": True,
    }


def _build_comparison(
    profiles: List[str],
    profile_results: Dict[str, List[Dict]],
    baseline_results: List[Dict],
) -> Dict:
    """构建不同 profile 的对比报告（包含完整分桶统计）。"""
    comparison = {
        "profiles": profiles,
        "sample_count": len(baseline_results),
        "summary": {},
        "detailed_metrics": {},
    }

    # 计算 baseline 准确率
    baseline_correct = sum(r.get("correct", 0) for r in baseline_results)
    baseline_total = len([r for r in baseline_results if r.get("error") is None])
    comparison["summary"]["baseline"] = {
        "correct": baseline_correct,
        "total": baseline_total,
        "accuracy": baseline_correct / baseline_total if baseline_total > 0 else 0,
    }

    # 计算每个 profile 的统计
    for profile in profiles:
        records = profile_results.get(profile, [])
        valid_records = [r for r in records if not r.get(f"{profile}_error") and r.get("privgate", {}).get("conflict") is not None]

        if not valid_records:
            comparison["summary"][profile] = {"error": "no_valid_records"}
            comparison["detailed_metrics"][profile] = {"error": "no_valid_records"}
            continue

        # 任务指标
        protected_correct = sum(r.get("protected_eval", {}).get("correct", 0) for r in valid_records)
        retention_count = sum(
            1 for r, b in zip(valid_records, baseline_results)
            if r.get("protected_eval", {}).get("pred_letter") == b.get("pred_letter")
            and r.get("protected_eval", {}).get("pred_letter") is not None
        )

        # 保护分桶统计
        must_counts = [r.get("counts", {}).get("must_count", 0) for r in valid_records]
        related_selected = [r.get("counts", {}).get("related_selected_count", 0) for r in valid_records]
        deleted_counts = [r.get("counts", {}).get("deleted_count", 0) for r in valid_records]
        total_atomic = [r.get("counts", {}).get("atomic_items_total", 0) for r in valid_records]

        # 计算 RELATED 和 IRRELEVANT（从总数减去 MUST 和 DELETED）
        related_total = [t - m for t, m in zip(total_atomic, must_counts)]
        related_deleted = [d for d in deleted_counts]
        irrelevant_counts = [t - m - rs for t, m, rs in zip(total_atomic, must_counts, related_selected)]

        # 风险统计
        risk_all_ident = [r.get("privgate", {}).get("risk_all", {}).get("raw_identifiability", 0) for r in valid_records]
        risk_all_harm = [r.get("privgate", {}).get("risk_all", {}).get("raw_harm", 0) for r in valid_records]
        risk_after_ident = [r.get("privgate", {}).get("risk_after", {}).get("raw_identifiability", 0) for r in valid_records]
        risk_after_harm = [r.get("privgate", {}).get("risk_after", {}).get("raw_harm", 0) for r in valid_records]

        def avg(lst):
            return round(sum(lst) / len(lst), 4) if lst else 0

        comparison["summary"][profile] = {
            "correct": protected_correct,
            "total": len(valid_records),
            "accuracy": round(protected_correct / len(valid_records), 4) if valid_records else 0,
            "retention": round(retention_count / len(valid_records), 4) if valid_records else 0,
            "avg_must": avg(must_counts),
            "avg_deleted": avg(deleted_counts),
            "avg_risk_ident_after": avg(risk_after_ident),
            "avg_risk_harm_after": avg(risk_after_harm),
        }

        # 详细分桶统计
        comparison["detailed_metrics"][profile] = {
            "per_sample_averages": {
                "must": avg(must_counts),
                "related_total": avg(related_total),
                "related_selected": avg(related_selected),
                "related_deleted": avg(related_deleted),
                "irrelevant": avg(irrelevant_counts),
                "deleted_total": avg(deleted_counts),
                "atomic_total": avg(total_atomic),
            },
            "total_counts": {
                "must": sum(must_counts),
                "related_total": sum(related_total),
                "related_selected": sum(related_selected),
                "related_deleted": sum(related_deleted),
                "irrelevant": sum(irrelevant_counts),
                "deleted_total": sum(deleted_counts),
                "atomic_total": sum(total_atomic),
            },
            "ratios": {
                "related_select_rate": round(sum(related_selected) / sum(related_total), 4) if sum(related_total) > 0 else 0,
                "atomic_delete_rate": round(sum(deleted_counts) / sum(total_atomic), 4) if sum(total_atomic) > 0 else 0,
                "must_ratio": round(sum(must_counts) / sum(total_atomic), 4) if sum(total_atomic) > 0 else 0,
            },
            "risk": {
                "identifiability_all": avg(risk_all_ident),
                "identifiability_after": avg(risk_after_ident),
                "identifiability_reduction": avg([a - b for a, b in zip(risk_all_ident, risk_after_ident)]),
                "harm_all": avg(risk_all_harm),
                "harm_after": avg(risk_after_harm),
                "harm_reduction": avg([a - b for a, b in zip(risk_all_harm, risk_after_harm)]),
            },
        }

    return comparison
