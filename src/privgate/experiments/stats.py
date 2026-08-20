"""实验原始结果整理与统计汇总。"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


RAW_RECORDS_JSONL = "records.jsonl"
RAW_RECORDS_CSV = "records_flat.csv"
SUMMARY_JSON = "summary.json"
REPORT_MD = "report.md"



def write_jsonl(records: Sequence[Dict[str, Any]], output_path: str | Path) -> Path:
    """把实验原始记录写为 JSONL。"""
    destination = Path(output_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False))
            handle.write("\n")
    return destination



def load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    """读取 JSONL 文件。"""
    source = Path(path).expanduser().resolve()
    records: List[Dict[str, Any]] = []
    with source.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            records.append(json.loads(stripped))
    return records



def write_flat_csv(records: Sequence[Dict[str, Any]], output_path: str | Path) -> Path:
    """把带嵌套结构的 JSON 记录压平为 CSV，便于人工查看。"""
    flattened = [flatten_record_for_csv(record) for record in records]
    destination = Path(output_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not flattened:
        with destination.open("w", encoding="utf-8-sig", newline="") as handle:
            handle.write("")
        return destination

    fieldnames = sorted({key for row in flattened for key in row.keys()})
    with destination.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in flattened:
            writer.writerow(row)
    return destination



def flatten_record_for_csv(record: Mapping[str, Any]) -> Dict[str, Any]:
    """提取最常用字段写入平铺 CSV。"""
    baseline = record.get("baseline", {}) or {}
    privgate = record.get("privgate", {}) or {}
    protected = record.get("protected_eval", {}) or {}
    counts = record.get("counts", {}) or {}
    texts = record.get("texts", {}) or {}
    qa = record.get("qa", {}) or {}
    dataset = record.get("dataset", {}) or {}
    timing = record.get("timing", {}) or {}
    risk_all = privgate.get("risk_all_released", {}) or {}
    risk_after = privgate.get("risk_after_selection", {}) or {}

    return {
        "sample_index": record.get("sample_index"),
        "sample_id": record.get("sample_id"),
        "source_split": dataset.get("source_split"),
        "question": qa.get("question"),
        "gold_letter": qa.get("gold_letter"),
        "baseline_pred": baseline.get("pred_letter"),
        "baseline_correct": baseline.get("correct"),
        "protected_pred": protected.get("pred_letter"),
        "protected_correct": protected.get("correct"),
        "conflict": privgate.get("conflict"),
        "conflict_reason": privgate.get("conflict_reason"),
        "final_text": privgate.get("final_text"),
        "must_texts": " | ".join(texts.get("must_texts", []) or []),
        "selected_related_texts": " | ".join(texts.get("related_selected_texts", []) or []),
        "deleted_related_texts": " | ".join(texts.get("related_deleted_texts", []) or []),
        "irrelevant_texts": " | ".join(texts.get("irrelevant_texts", []) or []),
        "source_entities_total": counts.get("source_entities_total"),
        "atomic_items_total": counts.get("atomic_items_total"),
        "must_count": counts.get("must_count"),
        "related_total_count": counts.get("related_total_count"),
        "related_selected_count": counts.get("related_selected_count"),
        "related_deleted_count": counts.get("related_deleted_count"),
        "irrelevant_count": counts.get("irrelevant_count"),
        "kept_atomic_count": counts.get("kept_atomic_count"),
        "deleted_atomic_count": counts.get("deleted_atomic_count"),
        "char_reduction_ratio": counts.get("char_reduction_ratio"),
        "risk_all_identifiability": risk_all.get("raw_identifiability"),
        "risk_all_harm": risk_all.get("raw_harm"),
        "risk_after_identifiability": risk_after.get("raw_identifiability"),
        "risk_after_harm": risk_after.get("raw_harm"),
        "baseline_latency_s": timing.get("baseline_answer_s"),
        "privgate_latency_s": timing.get("privgate_s"),
        "protected_latency_s": timing.get("protected_answer_s"),
        "total_latency_s": timing.get("total_s"),
        "trace_dir": privgate.get("trace_dir"),
    }



def build_stats_bundle(
    records: Sequence[Mapping[str, Any]],
    *,
    manifest: Optional[Mapping[str, Any]] = None,
) -> Tuple[Dict[str, Any], Dict[str, List[Dict[str, Any]]]]:
    """根据原始记录构建统计结果与表格。"""
    record_list = list(records)
    total_samples = len(record_list)

    baseline_correct = 0
    baseline_answered = 0
    baseline_enabled = 0
    protected_correct = 0
    protected_answered = 0
    protected_enabled = 0
    protected_skipped = 0
    conflict_count = 0
    baseline_error_count = 0
    protected_error_count = 0

    timing_baseline: List[float] = []
    timing_privgate: List[float] = []
    timing_protected: List[float] = []
    timing_total: List[float] = []

    count_keys = [
        "source_entities_total",
        "source_entities_kept_any",
        "source_entities_deleted_all",
        "atomic_items_total",
        "must_count",
        "related_total_count",
        "related_selected_count",
        "related_deleted_count",
        "irrelevant_count",
        "kept_atomic_count",
        "deleted_atomic_count",
        "input_chars",
        "output_chars",
        "char_reduction",
        "char_reduction_ratio",
    ]
    counts_acc = {key: [] for key in count_keys}

    risk_metrics = {
        "risk_all_identifiability": [],
        "risk_all_harm": [],
        "risk_after_identifiability": [],
        "risk_after_harm": [],
        "risk_reduction_identifiability": [],
        "risk_reduction_harm": [],
    }

    relevance_counter: Counter[str] = Counter()
    relevance_nonzero_counter: Counter[str] = Counter()
    source_category_counter: Dict[str, Counter[str]] = defaultdict(Counter)
    atomic_category_counter: Dict[str, Counter[str]] = defaultdict(Counter)
    subtype_counter: Dict[str, Counter[str]] = defaultdict(Counter)
    task_domain_counter: Counter[str] = Counter()
    conflict_reason_counter: Counter[str] = Counter()

    for record in record_list:
        baseline = record.get("baseline", {}) or {}
        protected = record.get("protected_eval", {}) or {}
        privgate = record.get("privgate", {}) or {}
        counts = record.get("counts", {}) or {}
        timing = record.get("timing", {}) or {}
        taskcard = privgate.get("taskcard", {}) or {}

        if baseline.get("enabled"):
            baseline_enabled += 1
            if baseline.get("error"):
                baseline_error_count += 1
            if baseline.get("answered"):
                baseline_answered += 1
            if int(baseline.get("correct") or 0):
                baseline_correct += 1
            if baseline.get("latency_s") is not None:
                timing_baseline.append(float(baseline.get("latency_s")))

        if protected.get("enabled"):
            protected_enabled += 1
            if protected.get("error"):
                protected_error_count += 1
            if protected.get("skipped"):
                protected_skipped += 1
            if protected.get("answered"):
                protected_answered += 1
            if int(protected.get("correct") or 0):
                protected_correct += 1
            if protected.get("latency_s") is not None:
                timing_protected.append(float(protected.get("latency_s")))

        if privgate.get("conflict"):
            conflict_count += 1
            reason = str(privgate.get("conflict_reason") or "unknown")
            conflict_reason_counter[reason] += 1

        if timing.get("privgate_s") is not None:
            timing_privgate.append(float(timing.get("privgate_s")))
        if timing.get("total_s") is not None:
            timing_total.append(float(timing.get("total_s")))

        for key in count_keys:
            value = counts.get(key)
            if value is not None:
                counts_acc[key].append(float(value))

        risk_all = privgate.get("risk_all_released", {}) or {}
        risk_after = privgate.get("risk_after_selection", {}) or {}
        all_i = _float_or_none(risk_all.get("raw_identifiability"))
        all_h = _float_or_none(risk_all.get("raw_harm"))
        after_i = _float_or_none(risk_after.get("raw_identifiability"))
        after_h = _float_or_none(risk_after.get("raw_harm"))
        if all_i is not None:
            risk_metrics["risk_all_identifiability"].append(all_i)
        if all_h is not None:
            risk_metrics["risk_all_harm"].append(all_h)
        if after_i is not None:
            risk_metrics["risk_after_identifiability"].append(after_i)
        if after_h is not None:
            risk_metrics["risk_after_harm"].append(after_h)
        if all_i is not None and after_i is not None:
            risk_metrics["risk_reduction_identifiability"].append(all_i - after_i)
        if all_h is not None and after_h is not None:
            risk_metrics["risk_reduction_harm"].append(all_h - after_h)

        task_domain = str(taskcard.get("task_domain") or taskcard.get("任务领域") or "未知")
        task_domain_counter[task_domain] += 1

        _update_stage_counters(
            source_category_counter,
            stage_name="source_before",
            items=privgate.get("entities", []) or [],
            category_key="category",
        )
        _update_stage_counters(
            atomic_category_counter,
            stage_name="atomic_all",
            items=privgate.get("atomic_items", []) or [],
            category_key="category",
        )
        for stage_name, items in (
            ("must", privgate.get("must_items", []) or []),
            ("related_selected", privgate.get("selected_related_items", []) or []),
            ("related_deleted", privgate.get("deleted_related_items", []) or []),
            ("irrelevant", privgate.get("irrelevant_items", []) or []),
        ):
            item_list = list(items)
            relevance_counter[stage_name] += len(item_list)
            if item_list:
                relevance_nonzero_counter[stage_name] += 1
            _update_stage_counters(atomic_category_counter, stage_name=stage_name, items=item_list, category_key="category")
            for item in item_list:
                subtype = str(item.get("subtype") or "其他")
                subtype_counter[stage_name][subtype] += 1

    baseline_accuracy_all = _safe_divide(baseline_correct, total_samples if baseline_enabled else 0)
    baseline_accuracy_answered = _safe_divide(baseline_correct, baseline_answered)
    protected_accuracy_all = _safe_divide(protected_correct, total_samples if protected_enabled else 0)
    protected_accuracy_answered = _safe_divide(protected_correct, protected_answered)

    summary = {
        "manifest": dict(manifest or {}),
        "sample_count": total_samples,
        "task_metrics": {
            "baseline_enabled_count": baseline_enabled,
            "baseline_answered_count": baseline_answered,
            "baseline_correct_count": baseline_correct,
            "baseline_accuracy_all_samples": baseline_accuracy_all,
            "baseline_accuracy_answered_only": baseline_accuracy_answered,
            "protected_enabled_count": protected_enabled,
            "protected_answered_count": protected_answered,
            "protected_skipped_count": protected_skipped,
            "protected_correct_count": protected_correct,
            "protected_accuracy_all_samples": protected_accuracy_all,
            "protected_accuracy_answered_only": protected_accuracy_answered,
            "retention_all_samples": _safe_divide(protected_accuracy_all, baseline_accuracy_all),
            "retention_answered_only": _safe_divide(protected_accuracy_answered, baseline_accuracy_answered),
            "conflict_count": conflict_count,
            "conflict_rate": _safe_divide(conflict_count, total_samples),
            "baseline_error_count": baseline_error_count,
            "protected_error_count": protected_error_count,
        },
        "protection_metrics": {
            "mean_source_entities_total": _safe_mean(counts_acc["source_entities_total"]),
            "mean_atomic_items_total": _safe_mean(counts_acc["atomic_items_total"]),
            "mean_must_count": _safe_mean(counts_acc["must_count"]),
            "mean_related_total_count": _safe_mean(counts_acc["related_total_count"]),
            "mean_related_selected_count": _safe_mean(counts_acc["related_selected_count"]),
            "mean_related_deleted_count": _safe_mean(counts_acc["related_deleted_count"]),
            "mean_irrelevant_count": _safe_mean(counts_acc["irrelevant_count"]),
            "mean_kept_atomic_count": _safe_mean(counts_acc["kept_atomic_count"]),
            "mean_deleted_atomic_count": _safe_mean(counts_acc["deleted_atomic_count"]),
            "atomic_keep_ratio_total": _safe_divide(sum(counts_acc["kept_atomic_count"]), sum(counts_acc["atomic_items_total"])),
            "atomic_delete_ratio_total": _safe_divide(sum(counts_acc["deleted_atomic_count"]), sum(counts_acc["atomic_items_total"])),
            "related_accept_ratio_total": _safe_divide(sum(counts_acc["related_selected_count"]), sum(counts_acc["related_total_count"])),
            "source_entity_keep_ratio_total": _safe_divide(sum(counts_acc["source_entities_kept_any"]), sum(counts_acc["source_entities_total"])),
            "mean_input_chars": _safe_mean(counts_acc["input_chars"]),
            "mean_output_chars": _safe_mean(counts_acc["output_chars"]),
            "mean_char_reduction": _safe_mean(counts_acc["char_reduction"]),
            "mean_char_reduction_ratio": _safe_mean(counts_acc["char_reduction_ratio"]),
        },
        "risk_metrics": {
            metric: _describe_numeric(values)
            for metric, values in risk_metrics.items()
        },
        "timing_metrics": {
            "baseline_answer_mean_s": _safe_mean(timing_baseline),
            "privgate_mean_s": _safe_mean(timing_privgate),
            "protected_answer_mean_s": _safe_mean(timing_protected),
            "total_mean_s": _safe_mean(timing_total),
        },
    }

    tables: Dict[str, List[Dict[str, Any]]] = {
        "relevance_breakdown.csv": [
            {
                "bucket": bucket,
                "total_count": total,
                "mean_per_sample": _safe_divide(total, total_samples),
                "nonzero_sample_rate": _safe_divide(relevance_nonzero_counter.get(bucket, 0), total_samples),
            }
            for bucket, total in (
                ("must", relevance_counter.get("must", 0)),
                ("related_selected", relevance_counter.get("related_selected", 0)),
                ("related_deleted", relevance_counter.get("related_deleted", 0)),
                ("irrelevant", relevance_counter.get("irrelevant", 0)),
            )
        ],
        "task_domain_breakdown.csv": [
            {"task_domain": domain, "count": count, "ratio": _safe_divide(count, total_samples)}
            for domain, count in sorted(task_domain_counter.items(), key=lambda item: (-item[1], item[0]))
        ],
        "conflict_reason_breakdown.csv": [
            {"conflict_reason": reason, "count": count, "ratio": _safe_divide(count, total_samples)}
            for reason, count in sorted(conflict_reason_counter.items(), key=lambda item: (-item[1], item[0]))
        ],
        "source_entity_category_breakdown.csv": _category_counter_to_rows(source_category_counter, total_samples),
        "atomic_category_breakdown.csv": _category_counter_to_rows(atomic_category_counter, total_samples),
        "subtype_breakdown.csv": _subtype_counter_to_rows(subtype_counter, total_samples),
        "risk_summary.csv": [
            {"metric": metric, **stats}
            for metric, stats in summary["risk_metrics"].items()
        ],
        "accuracy_metrics.csv": [
            {"metric": key, "value": value}
            for key, value in summary["task_metrics"].items()
        ],
        "protection_metrics.csv": [
            {"metric": key, "value": value}
            for key, value in summary["protection_metrics"].items()
        ],
        "timing_metrics.csv": [
            {"metric": key, "value": value}
            for key, value in summary["timing_metrics"].items()
        ],
    }
    return summary, tables



def write_stats_bundle(
    run_dir: str | Path,
    *,
    summary: Mapping[str, Any],
    tables: Mapping[str, Sequence[Mapping[str, Any]]],
) -> Path:
    """把统计结果写到 run_dir/stats 下。"""
    run_path = Path(run_dir).expanduser().resolve()
    stats_dir = run_path / "stats"
    stats_dir.mkdir(parents=True, exist_ok=True)

    summary_path = stats_dir / SUMMARY_JSON
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    for filename, rows in tables.items():
        destination = stats_dir / filename
        _write_rows_to_csv(rows, destination)

    report_path = stats_dir / REPORT_MD
    report_path.write_text(_build_markdown_report(summary, tables), encoding="utf-8")
    return stats_dir



def _write_rows_to_csv(rows: Sequence[Mapping[str, Any]], destination: Path) -> None:
    """把字典列表写成 CSV。"""
    destination.parent.mkdir(parents=True, exist_ok=True)
    row_list = list(rows)
    if not row_list:
        destination.write_text("", encoding="utf-8-sig")
        return
    fieldnames = sorted({key for row in row_list for key in row.keys()})
    with destination.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in row_list:
            writer.writerow(dict(row))



def _update_stage_counters(
    counter_map: Dict[str, Counter[str]],
    *,
    stage_name: str,
    items: Sequence[Mapping[str, Any]],
    category_key: str,
) -> None:
    """统计不同阶段的类别分布。"""
    for item in items:
        category = str(item.get(category_key) or "未知")
        counter_map[stage_name][category] += 1



def _category_counter_to_rows(counter_map: Mapping[str, Counter[str]], total_samples: int) -> List[Dict[str, Any]]:
    """把阶段-类别计数转成表格行。"""
    rows: List[Dict[str, Any]] = []
    for stage_name, counter in counter_map.items():
        stage_total = sum(counter.values())
        for category, count in sorted(counter.items(), key=lambda item: (-item[1], item[0])):
            rows.append(
                {
                    "stage": stage_name,
                    "category": category,
                    "count": count,
                    "ratio_within_stage": _safe_divide(count, stage_total),
                    "mean_per_sample": _safe_divide(count, total_samples),
                }
            )
    return rows



def _subtype_counter_to_rows(counter_map: Mapping[str, Counter[str]], total_samples: int) -> List[Dict[str, Any]]:
    """把阶段-子类型计数转成表格行。"""
    rows: List[Dict[str, Any]] = []
    for stage_name, counter in counter_map.items():
        stage_total = sum(counter.values())
        for subtype, count in sorted(counter.items(), key=lambda item: (-item[1], item[0])):
            rows.append(
                {
                    "stage": stage_name,
                    "subtype": subtype,
                    "count": count,
                    "ratio_within_stage": _safe_divide(count, stage_total),
                    "mean_per_sample": _safe_divide(count, total_samples),
                }
            )
    return rows



def _describe_numeric(values: Sequence[float]) -> Dict[str, Optional[float]]:
    """返回数值列表的简单描述统计。"""
    clean = [float(value) for value in values if value is not None and not math.isnan(float(value))]
    if not clean:
        return {"count": 0, "mean": None, "median": None, "p90": None, "min": None, "max": None}
    ordered = sorted(clean)
    return {
        "count": len(ordered),
        "mean": round(mean(ordered), 6),
        "median": round(median(ordered), 6),
        "p90": round(_percentile(ordered, 0.9), 6),
        "min": round(ordered[0], 6),
        "max": round(ordered[-1], 6),
    }



def _percentile(values: Sequence[float], quantile: float) -> float:
    """计算简单分位数。"""
    if not values:
        raise ValueError("空序列无法计算分位数。")
    if len(values) == 1:
        return float(values[0])
    position = (len(values) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(values[lower])
    lower_value = float(values[lower])
    upper_value = float(values[upper])
    return lower_value + (upper_value - lower_value) * (position - lower)



def _safe_mean(values: Sequence[float]) -> Optional[float]:
    """返回均值；空序列时返回 None。"""
    if not values:
        return None
    return round(mean(float(value) for value in values), 6)



def _safe_divide(numerator: Optional[float], denominator: Optional[float]) -> Optional[float]:
    """安全除法。"""
    if numerator is None or denominator in (None, 0):
        return None
    return round(float(numerator) / float(denominator), 6)



def _float_or_none(value: Any) -> Optional[float]:
    """尽量把值转成浮点数。"""
    if value is None:
        return None
    try:
        return float(value)
    except Exception:
        return None



def _build_markdown_report(
    summary: Mapping[str, Any],
    tables: Mapping[str, Sequence[Mapping[str, Any]]],
) -> str:
    """生成人类可读的 Markdown 报告。"""
    manifest = summary.get("manifest", {}) or {}
    task_metrics = summary.get("task_metrics", {}) or {}
    protection_metrics = summary.get("protection_metrics", {}) or {}
    timing_metrics = summary.get("timing_metrics", {}) or {}
    risk_metrics = summary.get("risk_metrics", {}) or {}

    lines = [
        "# PRIVGATE MedQA 实验统计报告",
        "",
        "## 运行配置",
        f"- task_name: {manifest.get('task_name', 'unknown')}",
        f"- protect_model: {manifest.get('protect_model', 'unknown')}",
        f"- eval_model: {manifest.get('eval_model', 'unknown')}",
        f"- profile: {manifest.get('profile', 'unknown')}",
        f"- input_csv: {manifest.get('input_csv', 'unknown')}",
        f"- sample_count: {summary.get('sample_count', 0)}",
        "",
        "## 任务效果",
        f"- baseline_accuracy_all_samples: {task_metrics.get('baseline_accuracy_all_samples')}",
        f"- protected_accuracy_all_samples: {task_metrics.get('protected_accuracy_all_samples')}",
        f"- retention_all_samples: {task_metrics.get('retention_all_samples')}",
        f"- conflict_rate: {task_metrics.get('conflict_rate')}",
        f"- protected_answered_count: {task_metrics.get('protected_answered_count')}",
        "",
        "## 保护统计",
        f"- mean_must_count: {protection_metrics.get('mean_must_count')}",
        f"- mean_related_total_count: {protection_metrics.get('mean_related_total_count')}",
        f"- mean_related_selected_count: {protection_metrics.get('mean_related_selected_count')}",
        f"- mean_related_deleted_count: {protection_metrics.get('mean_related_deleted_count')}",
        f"- mean_irrelevant_count: {protection_metrics.get('mean_irrelevant_count')}",
        f"- atomic_delete_ratio_total: {protection_metrics.get('atomic_delete_ratio_total')}",
        f"- mean_char_reduction_ratio: {protection_metrics.get('mean_char_reduction_ratio')}",
        "",
        "## 风险变化",
    ]
    for metric_name in (
        "risk_all_identifiability",
        "risk_after_identifiability",
        "risk_reduction_identifiability",
        "risk_all_harm",
        "risk_after_harm",
        "risk_reduction_harm",
    ):
        metric_stats = risk_metrics.get(metric_name, {}) or {}
        lines.append(
            f"- {metric_name}: mean={metric_stats.get('mean')}, median={metric_stats.get('median')}, p90={metric_stats.get('p90')}"
        )

    lines.extend(
        [
            "",
            "## 耗时",
            f"- baseline_answer_mean_s: {timing_metrics.get('baseline_answer_mean_s')}",
            f"- privgate_mean_s: {timing_metrics.get('privgate_mean_s')}",
            f"- protected_answer_mean_s: {timing_metrics.get('protected_answer_mean_s')}",
            f"- total_mean_s: {timing_metrics.get('total_mean_s')}",
            "",
            "## 输出文件",
        ]
    )
    for filename in sorted(tables.keys()):
        lines.append(f"- {filename}")
    lines.append(f"- {SUMMARY_JSON}")
    lines.append(f"- {REPORT_MD}")
    lines.append("")
    lines.append("## 说明")
    lines.append("- 原始逐条结果在 run_dir/raw 下；本报告与 CSV 汇总位于 run_dir/stats 下。")
    lines.append("- all_samples 指标会把冲突、跳过与错误统一记为未完成；更适合衡量整条 pipeline 的最终保持率。")
    return "\n".join(lines) + "\n"
