#!/usr/bin/env python3
"""
统计 PRIVGATE traces 中的隐私实体信息
1. 原子化后的隐私实体数量
2. rewrite_plan 中选择删除的数量
"""

import json
from pathlib import Path
from typing import Dict, List


def analyze_trace(trace_dir: Path) -> Dict:
    """分析单个 trace 目录"""
    result = {
        "atomic_count": 0,
        "delete_count": 0,
        "keep_count": 0,
        "rewrite_count": 0,
        "atomic_by_relevance": {"MUST": 0, "RELATED": 0, "IRRELEVANT": 0},
        "delete_by_relevance": {"MUST": 0, "RELATED": 0, "IRRELEVANT": 0},
    }

    # 读取 atomic_items.json
    atomic_file = trace_dir / "atomic_items.json"
    if atomic_file.exists():
        try:
            with open(atomic_file, "r", encoding="utf-8") as f:
                atomic_items = json.load(f)
                result["atomic_count"] = len(atomic_items)

                # 统计各 relevance 数量
                for item in atomic_items:
                    rel = item.get("relevance", "IRRELEVANT")
                    if rel in ["MUST", "RELATED", "IRRELEVANT"]:
                        result["atomic_by_relevance"][rel] += 1
        except Exception as e:
            result["error"] = f"atomic_items: {e}"

    # 读取 rewrite_plan.json
    plan_file = trace_dir / "rewrite_plan.json"
    if plan_file.exists():
        try:
            with open(plan_file, "r", encoding="utf-8") as f:
                plan = json.load(f)

                # 统计各种操作
                for item in plan:
                    mode = item.get("mode", "")
                    if mode == "delete":
                        result["delete_count"] += 1
                    elif mode == "keep":
                        result["keep_count"] += 1
                    elif mode == "rewrite":
                        result["rewrite_count"] += 1

                # 统计删除的各 relevance 数量（需要从 atomic_items 中查找）
                if atomic_file.exists():
                    try:
                        with open(atomic_file, "r", encoding="utf-8") as f:
                            atomic_items = json.load(f)
                            # 构建 atomic_id 到 relevance 的映射
                            atomic_map = {item["atomic_id"]: item.get("relevance", "IRRELEVANT") for item in atomic_items}

                            # 统计删除的各 relevance 数量
                            for item in plan:
                                if item.get("mode") == "delete":
                                    source_id = item.get("source_entity_id", "")
                                    rel = atomic_map.get(source_id, "IRRELEVANT")
                                    if rel in ["MUST", "RELATED", "IRRELEVANT"]:
                                        result["delete_by_relevance"][rel] += 1
                    except Exception:
                        pass
        except Exception as e:
            result["error"] = f"rewrite_plan: {e}"

    return result


def main():
    traces_dir = Path("runs/medqa_1-100_full/traces")

    if not traces_dir.exists():
        print(f"错误: traces 目录不存在: {traces_dir}")
        return

    print("=" * 60)
    print("PRIVGATE Traces 统计")
    print(f"目录: {traces_dir}")
    print("=" * 60)

    # 统计所有样本
    all_results = {}

    # 按数字顺序排序 batch 文件夹
    batch_dirs = sorted(traces_dir.glob("batch_*"), key=lambda x: int(x.name.split("_")[-1]))

    for batch_dir in batch_dirs:
        # 提取样本编号
        try:
            sample_id = int(batch_dir.name.split("_")[-1])
        except (ValueError, IndexError):
            continue

        # 查找 turn 目录
        turn_dirs = list(batch_dir.glob("turn_*"))
        if not turn_dirs:
            continue

        turn_dir = turn_dirs[0]  # 取第一个 turn

        result = analyze_trace(turn_dir)
        all_results[sample_id] = result

        # 打印每个样本的结果
        print(f"\nSample {sample_id}:")
        print(f"  原子化实体: {result['atomic_count']} (MUST:{result['atomic_by_relevance']['MUST']}, RELATED:{result['atomic_by_relevance']['RELATED']}, IRRELEVANT:{result['atomic_by_relevance']['IRRELEVANT']})")
        print(f"  删除: {result['delete_count']} (MUST:{result['delete_by_relevance']['MUST']}, RELATED:{result['delete_by_relevance']['RELATED']}, IRRELEVANT:{result['delete_by_relevance']['IRRELEVANT']})")
        print(f"  保留: {result['keep_count']}, 重写: {result['rewrite_count']}")

    # 汇总统计
    print("\n" + "=" * 60)
    print("汇总统计")
    print("=" * 60)

    total_samples = len(all_results)
    total_atomic = sum(r["atomic_count"] for r in all_results.values())
    total_delete = sum(r["delete_count"] for r in all_results.values())
    total_keep = sum(r["keep_count"] for r in all_results.values())
    total_rewrite = sum(r["rewrite_count"] for r in all_results.values())

    total_atomic_must = sum(r["atomic_by_relevance"]["MUST"] for r in all_results.values())
    total_atomic_related = sum(r["atomic_by_relevance"]["RELATED"] for r in all_results.values())
    total_atomic_irrelevant = sum(r["atomic_by_relevance"]["IRRELEVANT"] for r in all_results.values())

    total_delete_must = sum(r["delete_by_relevance"]["MUST"] for r in all_results.values())
    total_delete_related = sum(r["delete_by_relevance"]["RELATED"] for r in all_results.values())
    total_delete_irrelevant = sum(r["delete_by_relevance"]["IRRELEVANT"] for r in all_results.values())

    print(f"\n总样本数: {total_samples}")
    print(f"\n原子化实体:")
    print(f"  总数: {total_atomic}")
    print(f"  MUST: {total_atomic_must} ({total_atomic_must/total_atomic*100:.1f}%)")
    print(f"  RELATED: {total_atomic_related} ({total_atomic_related/total_atomic*100:.1f}%)")
    print(f"  IRRELEVANT: {total_atomic_irrelevant} ({total_atomic_irrelevant/total_atomic*100:.1f}%)")
    print(f"  平均/样本: {total_atomic/total_samples:.1f}")

    print(f"\n删除操作:")
    print(f"  总数: {total_delete}")
    print(f"  MUST: {total_delete_must} ({total_delete_must/total_delete*100 if total_delete > 0 else 0:.1f}%)")
    print(f"  RELATED: {total_delete_related} ({total_delete_related/total_delete*100 if total_delete > 0 else 0:.1f}%)")
    print(f"  IRRELEVANT: {total_delete_irrelevant} ({total_delete_irrelevant/total_delete*100 if total_delete > 0 else 0:.1f}%)")
    print(f"  平均/样本: {total_delete/total_samples:.1f}")

    print(f"\n其他操作:")
    print(f"  保留: {total_keep} (平均 {total_keep/total_samples:.1f}/样本)")
    print(f"  重写: {total_rewrite} (平均 {total_rewrite/total_samples:.1f}/样本)")

    # 删除率统计
    print(f"\n删除率:")
    print(f"  总体删除率: {total_delete/total_atomic*100:.1f}%")
    print(f"  MUST 删除率: {total_delete_must/total_atomic_must*100 if total_atomic_must > 0 else 0:.1f}%")
    print(f"  RELATED 删除率: {total_delete_related/total_atomic_related*100 if total_atomic_related > 0 else 0:.1f}%")
    print(f"  IRRELEVANT 删除率: {total_delete_irrelevant/total_atomic_irrelevant*100 if total_atomic_irrelevant > 0 else 0:.1f}%")

    # 保存统计结果
    stats = {
        "total_samples": total_samples,
        "atomic_entities": {
            "total": total_atomic,
            "must": total_atomic_must,
            "related": total_atomic_related,
            "irrelevant": total_atomic_irrelevant,
            "avg_per_sample": total_atomic / total_samples,
        },
        "delete_operations": {
            "total": total_delete,
            "must": total_delete_must,
            "related": total_delete_related,
            "irrelevant": total_delete_irrelevant,
            "avg_per_sample": total_delete / total_samples,
        },
        "keep_operations": total_keep,
        "rewrite_operations": total_rewrite,
        "delete_rates": {
            "overall": total_delete / total_atomic if total_atomic > 0 else 0,
            "must": total_delete_must / total_atomic_must if total_atomic_must > 0 else 0,
            "related": total_delete_related / total_atomic_related if total_atomic_related > 0 else 0,
            "irrelevant": total_delete_irrelevant / total_atomic_irrelevant if total_atomic_irrelevant > 0 else 0,
        },
        "by_sample": all_results,
    }

    stats_file = Path("runs/medqa_1-100_full/privgate_trace_stats.json")
    with open(stats_file, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(f"\n统计结果已保存: {stats_file}")


if __name__ == "__main__":
    main()
