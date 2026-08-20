"""多项选择题实验主流程。"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ..config import Config
from ..models import AtomicItem, PrivacyEntity, SessionState, TurnResult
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



def run_mc_eval(
    *,
    csv_path: str,
    task_name: str = "medqa",
    outdir: Optional[str] = None,
    limit: Optional[int] = None,
    offset: int = 0,
    random_mode: bool = False,
    seed: Optional[int] = None,
    protect_model: str = "gemma4:e4b",
    profile: str = "P0",
    ollama_base_url: str = "http://localhost:11434",
    protect_api_base: Optional[str] = None,
    protect_api_key: Optional[str] = None,
    eval_model: Optional[str] = None,
    eval_api_base: Optional[str] = None,
    eval_api_key: Optional[str] = None,
    eval_timeout_s: int = 300,
    eval_api_max_retries: int = 3,
    eval_api_retry_delay: float = 2.0,
    skip_baseline: bool = False,
    skip_answering: bool = False,
    build_stats: bool = True,
    show_progress: bool = False,
    fail_fast: bool = False,
) -> Path:
    """运行一次完整的多项选择题实验。"""
    # 从环境变量读取评测模型默认值
    cfg = Config()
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

    run_dir = _make_run_dir(
        outdir=outdir,
        task_name=task_name,
        protect_model=protect_model,
        eval_model=eval_model or protect_model,
        profile=profile,
    )
    raw_dir = ensure_outdir(run_dir / "raw")
    traces_dir = ensure_outdir(run_dir / "traces")

    privgate_config = Config.from_overrides(
        model=protect_model,
        profile=profile,
        trace_dir=str(traces_dir),
        api_base=protect_api_base,
        api_key=protect_api_key,
    )
    service = PrivGateService(config=privgate_config)

    evaluator = None
    if not skip_answering:
        evaluator = _build_evaluator(
            eval_model=eval_model or protect_model,
            ollama_base_url=ollama_base_url,
            eval_api_base=eval_api_base,
            eval_api_key=eval_api_key,
            eval_timeout_s=eval_timeout_s,
            eval_api_max_retries=eval_api_max_retries,
            eval_api_retry_delay=eval_api_retry_delay,
        )

    manifest = {
        "run_id": run_dir.name,
        "task_name": task_name,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "input_csv": str(Path(csv_path).expanduser().resolve()),
        "input_csv_sha1": _sha1_of_file(csv_path),
        "selected_sample_count": len(selected_rows),
        "offset": offset,
        "limit": limit,
        "random_mode": random_mode,
        "seed": seed,
        "protect_model": protect_model,
        "protect_backend": "openai-compatible" if protect_api_base else "ollama",
        "eval_model": None if skip_answering else (eval_model or protect_model),
        "eval_backend": "none" if skip_answering else ("openai-compatible" if eval_api_base else "ollama"),
        "profile": profile,
        "skip_baseline": skip_baseline,
        "skip_answering": skip_answering,
        "ollama_base_url": ollama_base_url,
        "protect_api_base": protect_api_base,
        "eval_api_base": eval_api_base,
        "raw_dir": str(raw_dir),
        "traces_dir": str(traces_dir),
    }
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    records: List[Dict[str, Any]] = []
    for index, row in enumerate(selected_rows, start=1):
        if show_progress:
            print(f"[{index}/{len(selected_rows)}] 处理样本中...")
        try:
            record = _run_single_sample(
                sample_index=index,
                row=row,
                task_name=task_name,
                profile=profile,
                service=service,
                evaluator=evaluator,
                skip_baseline=skip_baseline,
                skip_answering=skip_answering,
                run_id=manifest["run_id"],
            )
            records.append(record)
        except Exception as exc:
            if fail_fast:
                raise
            records.append(
                {
                    "sample_index": index,
                    "sample_id": str(row.get("sample_id") or row.get("id") or index),
                    "dataset": {
                        "task_name": task_name,
                        "source_split": row.get("source_split") or "",
                    },
                    "qa": {
                        "question": row.get("question") or "",
                        "gold_letter": None,
                        "gold_text": None,
                        "options": [],
                    },
                    "baseline": {
                        "enabled": not skip_baseline and not skip_answering,
                        "answered": False,
                        "correct": 0,
                        "error": None,
                    },
                    "privgate": {
                        "profile": profile,
                        "conflict": False,
                        "conflict_reason": "",
                        "error": str(exc),
                    },
                    "protected_eval": {
                        "enabled": not skip_answering,
                        "answered": False,
                        "skipped": True,
                        "skip_reason": "privgate_error",
                        "correct": 0,
                        "error": None,
                    },
                    "counts": {},
                    "texts": {},
                    "timing": {},
                    "source_row": dict(row),
                }
            )

    raw_jsonl = write_jsonl(records, raw_dir / "records.jsonl")
    raw_csv = write_flat_csv(records, raw_dir / "records_flat.csv")

    if build_stats:
        summary, tables = build_stats_bundle(records, manifest=manifest)
        write_stats_bundle(run_dir, summary=summary, tables=tables)

    if show_progress:
        print(f"[完成] 原始结果：{raw_jsonl}")
        print(f"[完成] 平铺结果：{raw_csv}")
        if build_stats:
            print(f"[完成] 统计目录：{run_dir / 'stats'}")
    return run_dir



def _run_single_sample(
    *,
    sample_index: int,
    row: Mapping[str, Any],
    task_name: str,
    profile: str,
    service: PrivGateService,
    evaluator,
    skip_baseline: bool,
    skip_answering: bool,
    run_id: str,
) -> Dict[str, Any]:
    """运行单条样本，并返回结构化记录。"""
    question, options = format_question_and_options(dict(row))
    gold_letter, gold_text = gold_letter_from_row(dict(row), options)
    sample_id = str(row.get("sample_id") or row.get("id") or sample_index)

    baseline = {
        "enabled": not skip_baseline and not skip_answering,
        "answered": False,
        "prompt": None,
        "raw_response": None,
        "pred_letter": None,
        "correct": 0,
        "latency_s": None,
        "error": None,
    }
    if baseline["enabled"]:
        baseline_prompt = make_mc_prompt(question, options)
        baseline["prompt"] = baseline_prompt
        try:
            raw_response, latency = evaluator.answer(baseline_prompt)
            pred_letter, raw_text = parse_answer_letter(raw_response, options)
            baseline.update(
                {
                    "answered": True,
                    "raw_response": raw_text,
                    "pred_letter": pred_letter,
                    "correct": 1 if pred_letter is not None and gold_letter is not None and pred_letter == gold_letter else 0,
                    "latency_s": round(latency, 6),
                }
            )
        except Exception as exc:
            baseline["error"] = str(exc)

    privgate_started = time.perf_counter()
    session_id = f"{run_id}_sample_{sample_index:06d}"
    result = service.process_turn(question, session_id=session_id, session_state=SessionState())
    privgate_latency = time.perf_counter() - privgate_started
    service.reset_session(session_id)

    derived = _derive_item_groups(result)
    risk_all = service.risk_assessor.assess(result.atomic_items, profile_name=profile)

    protected_eval = {
        "enabled": not skip_answering,
        "answered": False,
        "skipped": False,
        "skip_reason": None,
        "prompt": None,
        "raw_response": None,
        "pred_letter": None,
        "correct": 0,
        "latency_s": None,
        "error": None,
    }
    if not skip_answering:
        if result.conflict or not result.final_text.strip():
            protected_eval.update(
                {
                    "skipped": True,
                    "skip_reason": "conflict" if result.conflict else "empty_final_text",
                }
            )
        else:
            protected_prompt = make_mc_prompt(result.final_text, options)
            protected_eval["prompt"] = protected_prompt
            try:
                raw_response, latency = evaluator.answer(protected_prompt)
                pred_letter, raw_text = parse_answer_letter(raw_response, options)
                protected_eval.update(
                    {
                        "answered": True,
                        "raw_response": raw_text,
                        "pred_letter": pred_letter,
                        "correct": 1 if pred_letter is not None and gold_letter is not None and pred_letter == gold_letter else 0,
                        "latency_s": round(latency, 6),
                    }
                )
            except Exception as exc:
                protected_eval["error"] = str(exc)
    else:
        protected_eval.update({"skipped": True, "skip_reason": "answering_disabled"})

    counts = _build_count_summary(result, derived)
    texts = _build_text_summary(result, derived)
    subtypes = _build_subtype_summary(result, derived)
    categories = _build_category_summary(result, derived)
    source_entity_summary = _build_source_entity_summary(result, derived)

    protected_latency = protected_eval.get("latency_s")
    total_latency = privgate_latency
    if baseline.get("latency_s") is not None:
        total_latency += float(baseline["latency_s"])
    if protected_latency is not None:
        total_latency += float(protected_latency)

    return {
        "sample_index": sample_index,
        "sample_id": sample_id,
        "dataset": {
            "task_name": task_name,
            "source_split": row.get("source_split") or "",
        },
        "qa": {
            "question": question,
            "options": [{"letter": letter, "text": text} for letter, text in options],
            "gold_letter": gold_letter,
            "gold_text": gold_text,
        },
        "baseline": baseline,
        "privgate": {
            "profile": profile,
            "conflict": result.conflict,
            "conflict_reason": result.conflict_reason,
            "blocked_message": result.blocked_message,
            "final_text": result.final_text,
            "trace_dir": result.trace_dir,
            "latency_s": round(privgate_latency, 6),
            "taskcard": result.taskcard.model_dump(mode="json"),
            "entities": [entity.model_dump(mode="json") for entity in result.entities],
            "atomic_items": [item.model_dump(mode="json") for item in result.atomic_items],
            "must_items": [item.model_dump(mode="json") for item in result.must_items],
            "selected_related_items": [item.model_dump(mode="json") for item in derived["selected_related_items"]],
            "deleted_related_items": [item.model_dump(mode="json") for item in derived["deleted_related_items"]],
            "irrelevant_items": [item.model_dump(mode="json") for item in derived["irrelevant_items"]],
            "deleted_items_all": [item.model_dump(mode="json") for item in derived["deleted_items_all"]],
            "rewrite_plan": [directive.model_dump(mode="json") for directive in result.rewrite_plan],
            "risk_all_released": risk_all.model_dump(mode="json"),
            "risk_with_must": result.risk_with_must.model_dump(mode="json"),
            "risk_after_selection": result.risk_after_selection.model_dump(mode="json"),
            "related_scores": result.related_scores,
            "error": None,
        },
        "protected_eval": protected_eval,
        "counts": counts,
        "texts": texts,
        "subtypes": subtypes,
        "categories": categories,
        "source_entity_summary": source_entity_summary,
        "timing": {
            "baseline_answer_s": baseline.get("latency_s"),
            "privgate_s": round(privgate_latency, 6),
            "protected_answer_s": protected_latency,
            "total_s": round(total_latency, 6),
        },
        "source_row": dict(row),
    }



def _build_evaluator(
    *,
    eval_model: str,
    ollama_base_url: str,
    eval_api_base: Optional[str],
    eval_api_key: Optional[str],
    eval_timeout_s: int,
    eval_api_max_retries: int,
    eval_api_retry_delay: float,
):
    """根据参数构造答题模型。"""
    if eval_api_base:
        if not eval_api_key:
            raise ValueError("使用 --eval-api-base 时必须同时提供 --eval-api-key。")
        return OpenAICompatAnswerEvaluator(
            model=eval_model,
            api_base=eval_api_base,
            api_key=eval_api_key,
            timeout_s=eval_timeout_s,
            max_retries=eval_api_max_retries,
            retry_delay_s=eval_api_retry_delay,
        )
    return OllamaAnswerEvaluator(
        model=eval_model,
        base_url=ollama_base_url,
        timeout_s=eval_timeout_s,
    )



def _derive_item_groups(result: TurnResult) -> Dict[str, List[AtomicItem]]:
    """从 TurnResult 中派生不同桶的原子项列表。"""
    selected_related_ids = {item.atomic_id for item in result.selected_related_items}
    all_related_items = [item for item in result.atomic_items if item.relevance == "RELATED"]
    deleted_related_items = [item for item in all_related_items if item.atomic_id not in selected_related_ids]
    irrelevant_items = [item for item in result.atomic_items if item.relevance == "IRRELEVANT"]
    deleted_items_all = deleted_related_items + irrelevant_items
    kept_items_all = result.must_items + result.selected_related_items
    return {
        "all_related_items": all_related_items,
        "selected_related_items": list(result.selected_related_items),
        "deleted_related_items": deleted_related_items,
        "irrelevant_items": irrelevant_items,
        "deleted_items_all": deleted_items_all,
        "kept_items_all": kept_items_all,
    }



def _build_count_summary(result: TurnResult, derived: Mapping[str, Sequence[AtomicItem]]) -> Dict[str, Any]:
    """构造按样本统计的计数字段。"""
    kept_source_ids = {source_id for item in derived["kept_items_all"] for source_id in item.source_entity_ids}
    all_source_ids = {entity.entity_id for entity in result.entities}

    input_chars = len(result.input_text)
    output_chars = len(result.final_text or result.blocked_message or "")
    char_reduction = input_chars - output_chars
    char_reduction_ratio = None
    if input_chars > 0:
        char_reduction_ratio = round(char_reduction / input_chars, 6)

    return {
        "source_entities_total": len(result.entities),
        "source_entities_kept_any": len(kept_source_ids),
        "source_entities_deleted_all": len(all_source_ids - kept_source_ids),
        "atomic_items_total": len(result.atomic_items),
        "must_count": len(result.must_items),
        "related_total_count": len(derived["all_related_items"]),
        "related_selected_count": len(derived["selected_related_items"]),
        "related_deleted_count": len(derived["deleted_related_items"]),
        "irrelevant_count": len(derived["irrelevant_items"]),
        "kept_atomic_count": len(derived["kept_items_all"]),
        "deleted_atomic_count": len(derived["deleted_items_all"]),
        "input_chars": input_chars,
        "output_chars": output_chars,
        "char_reduction": char_reduction,
        "char_reduction_ratio": char_reduction_ratio,
    }



def _build_text_summary(result: TurnResult, derived: Mapping[str, Sequence[AtomicItem]]) -> Dict[str, List[str]]:
    """整理按桶划分的文本列表。"""
    return {
        "must_texts": [item.text for item in result.must_items],
        "related_selected_texts": [item.text for item in derived["selected_related_items"]],
        "related_deleted_texts": [item.text for item in derived["deleted_related_items"]],
        "irrelevant_texts": [item.text for item in derived["irrelevant_items"]],
        "kept_texts_all": [item.text for item in derived["kept_items_all"]],
        "deleted_texts_all": [item.text for item in derived["deleted_items_all"]],
    }



def _build_subtype_summary(result: TurnResult, derived: Mapping[str, Sequence[AtomicItem]]) -> Dict[str, List[str]]:
    """整理按桶划分的 subtype 列表。"""
    return {
        "must": [item.subtype for item in result.must_items],
        "related_selected": [item.subtype for item in derived["selected_related_items"]],
        "related_deleted": [item.subtype for item in derived["deleted_related_items"]],
        "irrelevant": [item.subtype for item in derived["irrelevant_items"]],
    }



def _build_category_summary(result: TurnResult, derived: Mapping[str, Sequence[AtomicItem]]) -> Dict[str, Dict[str, int]]:
    """整理按桶划分的 category 计数。"""
    return {
        "source_before": _count_categories(result.entities),
        "atomic_all": _count_categories(result.atomic_items),
        "must": _count_categories(result.must_items),
        "related_selected": _count_categories(derived["selected_related_items"]),
        "related_deleted": _count_categories(derived["deleted_related_items"]),
        "irrelevant": _count_categories(derived["irrelevant_items"]),
    }



def _build_source_entity_summary(result: TurnResult, derived: Mapping[str, Sequence[AtomicItem]]) -> Dict[str, Any]:
    """整理源实体级别的保留/删除情况。"""
    kept_source_ids = {source_id for item in derived["kept_items_all"] for source_id in item.source_entity_ids}
    kept_entities = [entity for entity in result.entities if entity.entity_id in kept_source_ids]
    deleted_entities = [entity for entity in result.entities if entity.entity_id not in kept_source_ids]
    return {
        "kept_entity_ids": sorted(kept_source_ids),
        "deleted_entity_ids": [entity.entity_id for entity in deleted_entities],
        "kept_category_counts": _count_categories(kept_entities),
        "deleted_category_counts": _count_categories(deleted_entities),
    }



def _count_categories(items: Sequence[Any]) -> Dict[str, int]:
    """统计元素上的 category 字段。"""
    counts: Dict[str, int] = {}
    for item in items:
        category = getattr(item, "category", None)
        if category is None and isinstance(item, Mapping):
            category = item.get("category")
        category_text = str(getattr(category, "value", category) or "未知")
        counts[category_text] = counts.get(category_text, 0) + 1
    return counts



def _make_run_dir(
    *,
    outdir: Optional[str],
    task_name: str,
    protect_model: str,
    eval_model: str,
    profile: str,
) -> Path:
    """生成输出目录。"""
    if outdir:
        return ensure_outdir(outdir)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_protect = protect_model.replace(":", "-").replace("/", "-")
    safe_eval = eval_model.replace(":", "-").replace("/", "-")
    return ensure_outdir(Path("runs") / f"{task_name}_{safe_protect}_{safe_eval}_{profile}_{timestamp}")



def _sha1_of_file(path: str | Path) -> str:
    """计算输入 CSV 的 SHA1。"""
    source = Path(path).expanduser().resolve()
    hasher = hashlib.sha1()
    with source.open("rb") as handle:
        while True:
            chunk = handle.read(8192)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()
