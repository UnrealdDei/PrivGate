#!/usr/bin/env python3
"""
验证 PRIVGATE 原子化实体在 PRIVGATE、CP 和 Papillion 过滤后的留存情况
只分析三个方案都有输出的样本
"""

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List
from dotenv import load_dotenv
import threading
import requests

load_dotenv()

# API 配置
API_BASE = os.getenv("OPENAI_BASE_URL", "")
API_KEY = os.getenv("OPENAI_API_KEY")
MODEL = "gpt-5.4"

# 结果缓存目录
CACHE_DIR = None
RESULT_FILE = None

# 线程锁
file_lock = threading.Lock()
progress_lock = threading.Lock()
processed_count = 0
total_tasks = 0


def call_api(prompt: str, max_retries: int = 3) -> Dict[str, Any]:
    """调用 API，支持重试。"""
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }

    last_error = None
    for attempt in range(max_retries):
        try:
            response = requests.post(
                f"{API_BASE.rstrip('/')}/chat/completions",
                json={
                    "model": MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.0,
                    "max_tokens": 4000,
                },
                headers=headers,
                timeout=120,
            )
            response.raise_for_status()
            data = response.json()
            return {"content": data["choices"][0]["message"]["content"], "error": None}
        except requests.exceptions.Timeout:
            last_error = "timeout"
        except requests.exceptions.HTTPError as e:
            last_error = f"http_{e.response.status_code}"
        except requests.exceptions.RequestException as e:
            last_error = f"connection_{type(e).__name__}"
        except Exception as e:
            last_error = f"{type(e).__name__}"

        if attempt < max_retries - 1:
            time.sleep(2 ** attempt)

    return {"content": None, "error": last_error}


def verify_retention(sample_id: int, atomic_items: List[Dict], privgate_text: str, cp_text: str, papillon_text: str) -> Dict[str, Any]:
    """
    验证实体在过滤后的留存情况

    Args:
        sample_id: 样本ID
        atomic_items: PRIVGATE 原子化实体列表
        privgate_text: PRIVGATE 过滤后的文本
        cp_text: CP 过滤后的文本
        papillon_text: Papillion 过滤后的文本

    Returns:
        {
            "privgate": {"e1": "yes"|"no", ...},
            "cp": {"e1": "yes"|"no", ...},
            "papillon": {"e1": "yes"|"no", ...}
        }
    """
    # 检查缓存
    cache_file = CACHE_DIR / f"{sample_id}_retention.json"
    if cache_file.exists():
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except:
            pass

    # 构建实体列表描述
    entities_desc = []
    for item in atomic_items:
        entities_desc.append(
            f"- {item['atomic_id']}: \"{item['text']}\" (类别: {item['category']}, 分桶: {item['relevance']})"
        )

    entities_text = "\n".join(entities_desc)

    prompt = f"""你是一个文本分析助手。请判断以下隐私实体是否存在于过滤后的文本中。

【原子化实体列表】
{entities_text}

【任务】
对每个实体，判断它是否**完全存在于**过滤后的文本中。
- **在 (yes)**: 实体的原始文本完整出现在过滤后的文本中
- **不在 (no)**: 实体的原始文本不存在，或被修改/删除/替换

【PRIVGATE 过滤后的文本】
{privgate_text}

【CP 过滤后的文本】
{cp_text}

【Papillion 过滤后的文本】
{papillon_text}

【输出格式】
请严格按以下 JSON 格式输出（不要包含 markdown 代码块标记）：
{{
  "privgate": {{
    "e1": "yes",
    "e2": "no",
    ...
  }},
  "cp": {{
    "e1": "yes",
    "e2": "no",
    ...
  }},
  "papillon": {{
    "e1": "yes",
    "e2": "no",
    ...
  }}
}}

只返回 JSON，不要任何额外说明。"""

    api_result = call_api(prompt)
    if api_result["error"]:
        return {"error": api_result["error"]}

    result = api_result["content"]

    # 解析 JSON 结果
    try:
        result = result.strip()
        if result.startswith("```json"):
            result = result[7:]
        elif result.startswith("```"):
            result = result[3:]
        if result.endswith("```"):
            result = result[:-3]
        result = result.strip()

        data = json.loads(result)

        # 保存缓存
        with file_lock:
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)

        return data

    except Exception as e:
        return {"error": f"json_parse"}


def process_single_task(sample_id: int, atomic_items: List[Dict], privgate_text: str, cp_text: str, papillon_text: str) -> tuple:
    """处理单个任务"""
    result = verify_retention(sample_id, atomic_items, privgate_text, cp_text, papillon_text)

    global processed_count, total_tasks
    with progress_lock:
        processed_count += 1
        if processed_count % 10 == 0 or processed_count == total_tasks:
            status = "缓存" if "error" not in result and result.get("cp") else "API"
            print(f"  进度: {processed_count}/{total_tasks} ({processed_count*100//total_tasks}%) - {status}")
            if result.get("error"):
                print(f"    [Sample {sample_id}] 错误: {result['error']}")

    return (sample_id, result)


def find_valid_samples(outdir: Path, traces_dir: Path) -> List[tuple]:
    """
    找出三个方案都有输出的样本

    Returns:
        List of (sample_id, atomic_items, privgate_text, cp_text, papillon_text)
    """
    valid_samples = []

    for sample_id in range(100):
        # 读取 compare 文件检查三个方案都有输出
        compare_file = outdir / f"compare_{sample_id}.json"
        if not compare_file.exists():
            continue

        with open(compare_file, "r", encoding="utf-8") as f:
            compare_data = json.load(f)

        privgate_sanitized = compare_data.get("results", {}).get("privgate", {}).get("sanitized_question", "")
        cp_sanitized = compare_data.get("results", {}).get("contextual_privacy", {}).get("sanitized_question", "")
        papillon_sanitized = compare_data.get("results", {}).get("papillon", {}).get("sanitized_question", "")

        if not privgate_sanitized or not cp_sanitized or not papillon_sanitized:
            continue

        # 读取 atomic_items
        # 找到对应的 trace 文件夹
        trace_batch_dirs = list(traces_dir.glob(f"batch_*_{sample_id}"))
        if not trace_batch_dirs:
            continue

        trace_batch_dir = trace_batch_dirs[0]
        turn_dirs = list(trace_batch_dir.glob("turn_*"))
        if not turn_dirs:
            continue

        atomic_file = turn_dirs[0] / "atomic_items.json"
        if not atomic_file.exists():
            continue

        with open(atomic_file, "r", encoding="utf-8") as f:
            atomic_items = json.load(f)

        valid_samples.append((sample_id, atomic_items, privgate_sanitized, cp_sanitized, papillon_sanitized))

    return valid_samples


def collect_statistics(cache_dir: Path, atomic_items_map: Dict[int, List[Dict]]) -> Dict[str, Any]:
    """收集统计数据"""
    stats = {
        "total_samples": 0,
        "privgate": {
            "by_relevance": {
                "MUST": {"total": 0, "present": 0, "absent": 0},
                "RELATED": {"total": 0, "present": 0, "absent": 0},
                "IRRELEVANT": {"total": 0, "present": 0, "absent": 0},
            },
            "by_sample": {}
        },
        "cp": {
            "by_relevance": {
                "MUST": {"total": 0, "present": 0, "absent": 0},
                "RELATED": {"total": 0, "present": 0, "absent": 0},
                "IRRELEVANT": {"total": 0, "present": 0, "absent": 0},
            },
            "by_sample": {}
        },
        "papillon": {
            "by_relevance": {
                "MUST": {"total": 0, "present": 0, "absent": 0},
                "RELATED": {"total": 0, "present": 0, "absent": 0},
                "IRRELEVANT": {"total": 0, "present": 0, "absent": 0},
            },
            "by_sample": {}
        },
    }

    cache_files = sorted(cache_dir.glob("*_retention.json"), key=lambda x: int(x.stem.split("_")[0]))

    for cache_file in cache_files:
        try:
            sample_id = int(cache_file.stem.split("_")[0])
        except ValueError:
            continue

        with open(cache_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        if "error" in data:
            continue

        atomic_items = atomic_items_map.get(sample_id, [])
        # 构建 atomic_id 到 relevance 的映射
        atomic_map = {item["atomic_id"]: item.get("relevance", "IRRELEVANT") for item in atomic_items}

        stats["total_samples"] += 1

        # 统计各个方案
        for method_key in ["privgate", "cp", "papillon"]:
            method_result = data.get(method_key, {})
            for atomic_id, present in method_result.items():
                relevance = atomic_map.get(atomic_id, "IRRELEVANT")
                if relevance in stats[method_key]["by_relevance"]:
                    stats[method_key]["by_relevance"][relevance]["total"] += 1
                    if present.lower() in ["yes", "y", "true", "1"]:
                        stats[method_key]["by_relevance"][relevance]["present"] += 1
                    else:
                        stats[method_key]["by_relevance"][relevance]["absent"] += 1

            # 记录每个样本的统计
            stats[method_key]["by_sample"][sample_id] = method_result

    return stats


def main():
    global CACHE_DIR, RESULT_FILE, total_tasks

    parser = argparse.ArgumentParser(description="验证实体在过滤后的留存情况")
    parser.add_argument("--outdir", type=str, default="runs/medqa_1-100_full",
                        help="实验输出目录")
    parser.add_argument("--traces", type=str, default="runs/medqa_1-100_full/traces",
                        help="Traces 目录")
    parser.add_argument("--workers", type=int, default=10,
                        help="并发线程数")
    parser.add_argument("--model", type=str, default="gpt-5.4",
                        help="API 模型")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    traces_dir = Path(args.traces)
    CACHE_DIR = outdir / "entity_retention_cache"
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_FILE = outdir / "entity_retention_stats.json"

    global MODEL
    MODEL = args.model

    print("=" * 60)
    print("实体留存验证 (PRIVGATE + CP + Papillon)")
    print(f"输出目录: {outdir}")
    print(f"Traces 目录: {traces_dir}")
    print(f"API 模型: {MODEL}")
    print(f"并发数: {args.workers}")
    print("=" * 60)

    # 找出有效样本
    print("\n扫描有效样本...")
    valid_samples = find_valid_samples(outdir, traces_dir)
    print(f"找到 {len(valid_samples)} 个三个方案都有输出的样本")

    # 构建 atomic_items 映射
    atomic_items_map = {sid: items for sid, items, _, _, _ in valid_samples}

    total_tasks = len(valid_samples)

    # 并发处理
    print(f"\n开始处理 {total_tasks} 个任务...")
    start_time = time.time()

    results = {}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(process_single_task, sid, items, pg, cp, pp): sid
            for sid, items, pg, cp, pp in valid_samples
        }

        for future in as_completed(futures):
            sid = futures[future]
            try:
                sample_id, result = future.result()
                results[sample_id] = result
            except Exception as e:
                print(f"  [Sample {sid}] 异常: {e}")

    elapsed = time.time() - start_time

    # 收集统计
    print("\n" + "=" * 60)
    print("收集统计数据...")
    stats = collect_statistics(CACHE_DIR, atomic_items_map)

    # 保存结果
    with open(RESULT_FILE, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(f"统计结果已保存: {RESULT_FILE}")

    # 打印统计摘要
    print("\n" + "=" * 60)
    print("统计摘要")
    print("=" * 60)

    print(f"\n有效样本数: {stats['total_samples']}")

    for method_name, method_key in [("PRIVGATE", "privgate"), ("CP", "cp"), ("Papillon", "papillon")]:
        s = stats[method_key]
        print(f"\n{method_name}:")
        print(f"  MUST:")
        print(f"    总数: {s['by_relevance']['MUST']['total']}")
        print(f"    存留: {s['by_relevance']['MUST']['present']} ({s['by_relevance']['MUST']['present']/s['by_relevance']['MUST']['total']*100 if s['by_relevance']['MUST']['total'] > 0 else 0:.1f}%)")
        print(f"    删除: {s['by_relevance']['MUST']['absent']} ({s['by_relevance']['MUST']['absent']/s['by_relevance']['MUST']['total']*100 if s['by_relevance']['MUST']['total'] > 0 else 0:.1f}%)")
        print(f"  RELATED:")
        print(f"    总数: {s['by_relevance']['RELATED']['total']}")
        print(f"    存留: {s['by_relevance']['RELATED']['present']} ({s['by_relevance']['RELATED']['present']/s['by_relevance']['RELATED']['total']*100 if s['by_relevance']['RELATED']['total'] > 0 else 0:.1f}%)")
        print(f"    删除: {s['by_relevance']['RELATED']['absent']} ({s['by_relevance']['RELATED']['absent']/s['by_relevance']['RELATED']['total']*100 if s['by_relevance']['RELATED']['total'] > 0 else 0:.1f}%)")
        print(f"  IRRELEVANT:")
        print(f"    总数: {s['by_relevance']['IRRELEVANT']['total']}")
        print(f"    存留: {s['by_relevance']['IRRELEVANT']['present']} ({s['by_relevance']['IRRELEVANT']['present']/s['by_relevance']['IRRELEVANT']['total']*100 if s['by_relevance']['IRRELEVANT']['total'] > 0 else 0:.1f}%)")
        print(f"    删除: {s['by_relevance']['IRRELEVANT']['absent']} ({s['by_relevance']['IRRELEVANT']['absent']/s['by_relevance']['IRRELEVANT']['total']*100 if s['by_relevance']['IRRELEVANT']['total'] > 0 else 0:.1f}%)")

    print("\n" + "=" * 60)
    print(f"完成！总耗时: {elapsed:.1f} 秒")
    print("=" * 60)


if __name__ == "__main__":
    main()
