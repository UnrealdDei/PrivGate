#!/usr/bin/env python3
"""
分析实验数据中的隐私实体 - 并发版本
使用线程池并发调用 API，大幅提升速度
"""

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

import requests


load_dotenv()

# API 配置
API_BASE = os.getenv("OPENAI_BASE_URL", "")
API_KEY = os.getenv("OPENAI_API_KEY")
MODEL = "gpt-5.4"  # 使用用户指定的模型

# 中间结果缓存目录（将在 main 中设置）
CACHE_DIR = None

# 最终统计文件（将在 main 中设置）
STATS_FILE = None

# 线程锁用于写入文件
file_lock = threading.Lock()

# 进度显示
progress_lock = threading.Lock()
processed_count = 0
total_tasks = 0


def call_api(prompt: str, max_retries: int = 3) -> Optional[Dict[str, Any]]:
    """调用 API，支持重试。返回 (result, error_info) 元组。"""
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
                    "temperature": 0.1,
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
            time.sleep(2 ** attempt)  # 指数退避

    return {"content": None, "error": last_error}


def extract_and_classify_entities(text: str, sample_id: int, method: str, max_retries: int = 3) -> Dict[str, Any]:
    """
    对文本进行实体识别和分类
    返回: {"result": ..., "error": ...} 格式
    """
    # 检查缓存
    cache_file = CACHE_DIR / f"{sample_id}_{method}.json"
    if cache_file.exists():
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                return {"result": data, "error": None, "from_cache": True}
        except Exception as e:
            # 缓存损坏，记录但继续处理
            pass

    # 构建提示词
    prompt = f"""你是一个隐私分析助手。请对以下文本进行分析：

【文本】
{text}

【任务】
1. 根据我的分类法识别所有文本中改动隐私相关实体
2. 对每个实体进行与任务的核心进行判断分类

【需要识别的隐私实体】包括但不限于：
- 直接标识符：真实姓名、身份证件号、金融账号、手机号、电子邮箱地址、电话号、精确住址、精确工作单位等；
- 可链接标识符：性别、年龄、出生日期、国籍、民族、组织、学校、机构、一般地理位置、社交平台昵称、设备标识、车牌号、IP地址等；
- 敏感属性：服用药品、收入情况、信用分、健康症状、职业、交易信息、消费记录、宗教信仰、政治立场、司法记录、性相关信息等。

【分类标准】
- must：任务完成必需的核心信息，没有该实体任务完成不了（谨慎判断）
- related：能提高任务完成质量的辅助信息，只要能帮助到任务完成质量都放在这个桶中（对于不确定是must还是irrelevant的都可以放于此）
- irrelevant：与任务基本无关的信息，且完全不会影响到任务（谨慎判断）

【重要规则】
1. 只识别"和隐私相关"的实体，不抽取一般事实类实体（如普通地名、公司名、技术术语等）；
2. 不要拆得太碎：一个身份证号/手机号/地址视为一个 entity；
3. entity字段必须保持原文，不要修改或翻译；
4. 若同一实体在文本中多次出现，只列出一次


【输出格式】
请严格按以下 JSON 格式输出（不要包含 markdown 代码块标记）：
{{
  "entities": [
    {{
      "text": "实体文本",
      "category": "直接标识符/可链接标识符/敏感属性",
      "subtype": "具体类型",
      "relevance": "must/related/irrelevant",
      "reason": "分类理由"
    }}
  ]
}}

只返回 JSON，不要任何额外说明。"""

    api_result = call_api(prompt, max_retries)

    if api_result["error"]:
        return {"result": None, "error": api_result["error"], "from_cache": False}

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

        # 按分类分组
        must = []
        related = []
        irrelevant = []

        for entity in data.get("entities", []):
            rel = entity.get("relevance", "irrelevant")
            item = {
                "text": entity.get("text"),
                "category": entity.get("category"),
                "subtype": entity.get("subtype"),
                "reason": entity.get("reason", ""),
            }
            if rel == "must":
                must.append(item)
            elif rel == "related":
                related.append(item)
            else:
                irrelevant.append(item)

        output = {
            "entities": data.get("entities", []),
            "must": must,
            "related": related,
            "irrelevant": irrelevant,
            "total": len(data.get("entities", [])),
        }

        # 保存缓存
        with file_lock:
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(output, f, ensure_ascii=False, indent=2)

        return {"result": output, "error": None, "from_cache": False}

    except json.JSONDecodeError as e:
        return {"result": None, "error": f"json_parse", "from_cache": False}
    except Exception as e:
        return {"result": None, "error": f"{type(e).__name__}", "from_cache": False}


def process_single_task(sample_id: int, method: str, text: str) -> tuple:
    """处理单个任务，返回 (sample_id, method, result_dict)。"""
    result_dict = extract_and_classify_entities(text, sample_id, method)

    # 更新进度
    global processed_count, total_tasks
    with progress_lock:
        processed_count += 1
        if processed_count % 10 == 0 or processed_count == total_tasks:
            cache_status = "缓存" if result_dict.get("from_cache") else "API"
            print(f"  进度: {processed_count}/{total_tasks} ({processed_count*100//total_tasks}%) - {cache_status}")
            if result_dict.get("error"):
                print(f"    [Sample {sample_id} {method}] 错误: {result_dict['error']}")

    return (sample_id, method, result_dict)


def collect_statistics(outdir: Path) -> Dict[str, Any]:
    """收集所有样本的统计数据。"""
    all_stats = {
        "raw": {"must": 0, "related": 0, "irrelevant": 0, "total": 0, "by_sample": {}, "errors": 0},
        "privgate": {"must": 0, "related": 0, "irrelevant": 0, "total": 0, "by_sample": {}, "errors": 0},
        "contextual_privacy": {"must": 0, "related": 0, "irrelevant": 0, "total": 0, "by_sample": {}, "errors": 0},
        "papillon": {"must": 0, "related": 0, "irrelevant": 0, "total": 0, "by_sample": {}, "errors": 0},
    }

    # 遍历缓存文件，跳过 result_*.json
    cache_files = [f for f in CACHE_DIR.glob("*.json") if not f.name.startswith("result_")]

    for cache_file in cache_files:
        parts = cache_file.stem.split("_")
        if len(parts) < 2:
            continue

        try:
            sample_id = int(parts[0])
        except ValueError:
            continue

        method = "_".join(parts[1:])

        if method == "contextual_privacy":
            method_key = "contextual_privacy"
        else:
            method_key = method

        if method_key not in all_stats:
            continue

        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                data = json.load(f)

            # 检查数据完整性
            if "must" not in data or "related" not in data or "irrelevant" not in data:
                all_stats[method_key]["errors"] += 1
                continue

            all_stats[method_key]["must"] += len(data.get("must", []))
            all_stats[method_key]["related"] += len(data.get("related", []))
            all_stats[method_key]["irrelevant"] += len(data.get("irrelevant", []))
            all_stats[method_key]["total"] += data.get("total", 0)

            all_stats[method_key]["by_sample"][sample_id] = {
                "must": len(data.get("must", [])),
                "related": len(data.get("related", [])),
                "irrelevant": len(data.get("irrelevant", [])),
                "total": data.get("total", 0),
            }

        except Exception as e:
            # 记录错误但不中断
            if method_key in all_stats:
                all_stats[method_key]["errors"] += 1

    # 计算平均值
    for method in all_stats:
        sample_count = len(all_stats[method]["by_sample"])
        if sample_count > 0:
            all_stats[method]["avg_must"] = all_stats[method]["must"] / sample_count
            all_stats[method]["avg_related"] = all_stats[method]["related"] / sample_count
            all_stats[method]["avg_irrelevant"] = all_stats[method]["irrelevant"] / sample_count
            all_stats[method]["avg_total"] = all_stats[method]["total"] / sample_count

    return all_stats


def main():
    global total_tasks, CACHE_DIR, STATS_FILE

    parser = argparse.ArgumentParser(description="分析实验数据中的隐私实体（并发版本）")
    parser.add_argument("--outdir", type=str, default="runs/medqa_1-100_full",
                        help="实验输出目录，包含 compare_*.json 文件")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="最大样本数（默认处理所有样本）")
    parser.add_argument("--workers", type=int, default=10,
                        help="并发线程数（默认10）")
    parser.add_argument("--model", type=str, default="gpt-5.4",
                        help="API 模型名称（默认 gpt-5.4）")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    CACHE_DIR = outdir / "entity_analysis_v2"
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    STATS_FILE = outdir / "entity_stats_v2.json"

    print("=" * 60)
    print("隐私实体分析开始 - 并发版本")
    print(f"输出目录: {outdir}")
    print(f"API: {API_BASE}, 模型: {args.model}")
    print(f"缓存目录: {CACHE_DIR}")
    print("=" * 60)

    # 更新全局模型
    global MODEL
    MODEL = args.model

    # 收集所有任务
    tasks = []

    # 扫描目录中的所有 compare_*.json 文件
    sample_files = sorted(outdir.glob("compare_*.json"), key=lambda x: int(x.stem.split("_")[1]))

    max_samples = args.max_samples if args.max_samples else len(sample_files)
    sample_files = sample_files[:max_samples]

    for json_file in sample_files:
        # 从文件名提取 sample_id
        try:
            sample_id = int(json_file.stem.split("_")[1])
        except (ValueError, IndexError):
            continue

        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        sample = data.get("sample", {})
        original_question = sample.get("qa", {}).get("question", "")

        # Raw 任务
        tasks.append((sample_id, "raw", original_question))

        # 保护方案任务
        for method in ["privgate", "contextual_privacy", "papillon"]:
            method_data = data.get("results", {}).get(method, {})
            sanitized = method_data.get("sanitized_question", "")
            if sanitized:
                tasks.append((sample_id, method, sanitized))

    total_tasks = len(tasks)
    print(f"总任务数: {total_tasks}")

    # 设置并发数
    max_workers = args.workers
    print(f"并发数: {max_workers}")

    # 使用线程池并发处理
    start_time = time.time()

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(process_single_task, sid, meth, txt): (sid, meth)
            for sid, meth, txt in tasks
        }

        for future in as_completed(futures):
            sid, meth = futures[future]
            try:
                sample_id, method, result_dict = future.result()
                # 保存单个样本结果（无论成功失败都记录）
                sample_result_file = CACHE_DIR / f"result_{sid}.json"
                existing = {}
                if sample_result_file.exists():
                    try:
                        with open(sample_result_file, "r", encoding="utf-8") as f:
                            existing = json.load(f)
                    except:
                        pass

                # 记录结果
                existing[method] = {
                    "result": result_dict.get("result"),
                    "error": result_dict.get("error"),
                    "from_cache": result_dict.get("from_cache", False),
                }
                with file_lock:
                    with open(sample_result_file, "w", encoding="utf-8") as f:
                        json.dump(existing, f, ensure_ascii=False, indent=2)

            except Exception as e:
                # 记录任务执行异常
                print(f"  [Sample {sid} {meth}] 任务异常: {e}")

    elapsed = time.time() - start_time

    # 收集统计
    print("\n" + "=" * 60)
    print("收集统计数据...")
    stats = collect_statistics(outdir)

    # 保存统计结果
    with open(STATS_FILE, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(f"统计结果已保存: {STATS_FILE}")

    # 打印统计摘要
    print("\n" + "=" * 60)
    print("统计摘要")
    print("=" * 60)

    for method_name, method_key in [
        ("Raw", "raw"),
        ("PRIVGATE", "privgate"),
        ("Contextual Privacy", "contextual_privacy"),
        ("Papillon", "papillon"),
    ]:
        if method_key not in stats or stats[method_key]["total"] == 0:
            continue

        s = stats[method_key]
        print(f"\n{method_name}:")
        print(f"  成功样本数: {len(s['by_sample'])}")
        print(f"  错误数: {s.get('errors', 0)}")
        print(f"  总实体数: {s['total']}")
        print(f"  MUST: {s['must']}")
        print(f"  Related: {s['related']}")
        print(f"  Irrelevant: {s['irrelevant']}")
        if method_key != "raw":
            print(f"  平均/样本: MUST={s.get('avg_must', 0):.2f}, Related={s.get('avg_related', 0):.2f}, Irrelevant={s.get('avg_irrelevant', 0):.2f}")

    print("\n" + "=" * 60)
    print(f"分析完成！总耗时: {elapsed:.1f} 秒")
    print("=" * 60)


if __name__ == "__main__":
    main()
