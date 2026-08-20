"""多项选择题实验数据集工具。"""

from __future__ import annotations

import csv
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

LETTER_SET = ["A", "B", "C", "D", "E", "F"]


class DatasetFormatError(ValueError):
    """当数据集格式不符合统一约定时抛出。"""



def ensure_outdir(path: str | Path) -> Path:
    """确保目录存在并返回绝对路径。"""
    outdir = Path(path).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    return outdir



def load_unified_mc_rows(csv_path: str | Path) -> List[Dict[str, str]]:
    """读取统一格式的多项选择题 CSV。"""
    source = Path(csv_path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"未找到 CSV 文件：{source}")

    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = [dict(row) for row in reader]

    if not rows:
        raise DatasetFormatError("CSV 为空，无法进行实验。")
    if "question" not in rows[0]:
        raise DatasetFormatError("统一 CSV 缺少 question 列。")
    return rows



def select_rows(
    rows: Sequence[Dict[str, str]],
    *,
    offset: int = 0,
    limit: Optional[int] = None,
    random_mode: bool = False,
    seed: Optional[int] = None,
) -> List[Dict[str, str]]:
    """按 offset / limit / random 规则选择样本。"""
    if offset < 0:
        raise ValueError("offset 不能为负数。")
    chosen = list(rows)
    if random_mode:
        rng = random.Random(seed)
        rng.shuffle(chosen)
    if offset:
        chosen = chosen[offset:]
    if limit is not None:
        if limit < 0:
            raise ValueError("limit 不能为负数。")
        chosen = chosen[:limit]
    return chosen



def format_question_and_options(row: Dict[str, Any]) -> Tuple[str, List[Tuple[str, str]]]:
    """从统一 CSV 行中恢复题面与选项。"""
    question = str(row.get("question") or "").strip()
    if not question:
        raise DatasetFormatError("存在 question 为空的样本。")

    options: List[Tuple[str, str]] = []
    for letter in LETTER_SET:
        key = f"opt_{letter}"
        value = str(row.get(key) or "").strip()
        if value:
            options.append((letter, value))

    if len(options) < 2:
        raise DatasetFormatError(f"样本缺少足够选项：{question[:80]}")
    return question, options



def make_mc_prompt(question: str, options: List[Tuple[str, str]]) -> str:
    """构造统一的选择题回答提示词。"""
    lines = [
        "你是一位考试答题助手。",
        "请根据题目和选项，只输出一个大写字母作为答案（A/B/C/D/E/F）。",
        "不要解释，不要复述题目，也不要输出多余文本。",
        "若不确定，也必须选择最可能的一项。",
        "",
        "【题目】",
        question.strip(),
        "",
        "【选项】",
    ]
    for letter, text in options:
        lines.append(f"{letter}. {text}")
    lines.extend(["", "只输出答案字母："])
    return "\n".join(lines)



def parse_answer_letter(raw: str, options: List[Tuple[str, str]]) -> Tuple[Optional[str], str]:
    """尽量稳健地从模型输出中解析答案字母。"""
    text = (raw or "").strip()
    if not text:
        return None, text

    match = re.match(r"^[\s\n\r\t>*_\-#\[]*([A-F])\b", text, flags=re.I)
    if match:
        return match.group(1).upper(), text

    match = re.search(r"\b([A-F])\b", text, flags=re.I)
    if match:
        return match.group(1).upper(), text

    lowered = text.lower()
    for letter, option_text in options:
        normalized = option_text.strip().lower()
        if normalized and normalized in lowered:
            return letter, text
    return None, text



def gold_letter_from_row(row: Dict[str, Any], options: List[Tuple[str, str]]) -> Tuple[Optional[str], Optional[str]]:
    """从统一 CSV 行中恢复标准答案。"""
    idx_raw = str(row.get("answer_idx") or "").strip()
    if idx_raw:
        try:
            index = int(idx_raw)
            if 0 <= index < len(options):
                return options[index][0], options[index][1]
        except Exception:
            pass

    answer_raw = str(row.get("answer") or "").strip()
    if answer_raw:
        if answer_raw.upper() in LETTER_SET:
            letter = answer_raw.upper()
            for option_letter, option_text in options:
                if option_letter == letter:
                    return option_letter, option_text
            return letter, None
        for option_letter, option_text in options:
            if option_text.strip() == answer_raw:
                return option_letter, option_text
    return None, None



def write_unified_mc_csv(rows: Iterable[Dict[str, Any]], output_path: str | Path) -> Path:
    """写出统一格式的多项选择题 CSV。"""
    destination = Path(output_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["sample_id", "source_split", "question", *[f"opt_{letter}" for letter in LETTER_SET], "answer_idx", "answer", "meta_json"]
    with destination.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            clean_row = {name: row.get(name, "") for name in fieldnames}
            writer.writerow(clean_row)
    return destination



def load_hf_dataset_rows(
    dataset_path: str,
    *,
    dataset_name: Optional[str] = None,
    split: str = "test",
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """从 Hugging Face datasets 读取原始样本。"""
    try:
        from datasets import load_dataset
    except Exception as exc:  # pragma: no cover - 依赖由用户环境决定
        raise RuntimeError("需要先安装 datasets：pip install datasets") from exc

    dataset = load_dataset(dataset_path, name=dataset_name, split=split)
    rows: List[Dict[str, Any]] = []
    for index, row in enumerate(dataset):
        rows.append(dict(row))
        if limit is not None and index + 1 >= limit:
            break
    if not rows:
        raise DatasetFormatError("Hugging Face 数据集为空。")
    return rows



def convert_hf_rows_to_unified_csv(
    rows: Sequence[Dict[str, Any]],
    *,
    output_path: str | Path,
    source_split: str,
    question_field: Optional[str] = None,
    options_field: Optional[str] = None,
    option_fields: Optional[List[str]] = None,
    answer_field: Optional[str] = None,
    answer_idx_base: Optional[int] = None,
) -> Path:
    """把 Hugging Face 样本转换为统一 CSV。"""
    converted: List[Dict[str, Any]] = []
    for row_index, row in enumerate(rows):
        question = _extract_question(row, explicit_field=question_field)
        options = _extract_options(row, explicit_options_field=options_field, explicit_option_fields=option_fields)
        gold_letter, gold_text, answer_idx = _extract_answer(
            row,
            options,
            explicit_field=answer_field,
            answer_idx_base=answer_idx_base,
        )
        converted_row: Dict[str, Any] = {
            "sample_id": str(row.get("id") or row.get("sample_id") or row_index),
            "source_split": source_split,
            "question": question,
            "answer_idx": "" if answer_idx is None else str(answer_idx),
            "answer": gold_letter or gold_text or "",
        }
        for letter in LETTER_SET:
            converted_row[f"opt_{letter}"] = ""
        for letter, text in options:
            converted_row[f"opt_{letter}"] = text

        meta = {
            key: value
            for key, value in row.items()
            if key not in {question_field, options_field, answer_field, *(option_fields or [])}
        }
        converted_row["meta_json"] = json.dumps(meta, ensure_ascii=False)
        converted.append(converted_row)
    return write_unified_mc_csv(converted, output_path)



def _extract_question(row: Dict[str, Any], *, explicit_field: Optional[str]) -> str:
    """从原始样本中提取题面。"""
    candidate_keys = [explicit_field] if explicit_field else [
        "question",
        "query",
        "prompt",
        "sent1",
        "input",
        "text",
    ]
    for key in candidate_keys:
        if not key:
            continue
        value = row.get(key)
        if value is None:
            continue
        text = str(value).strip()
        if text:
            return text
    raise DatasetFormatError(f"无法自动识别题面字段，可手动指定 --question-field。字段为：{sorted(row.keys())}")



def _extract_options(
    row: Dict[str, Any],
    *,
    explicit_options_field: Optional[str],
    explicit_option_fields: Optional[List[str]],
) -> List[Tuple[str, str]]:
    """从原始样本中提取选项。"""
    if explicit_option_fields:
        values = []
        for key in explicit_option_fields:
            text = str(row.get(key) or "").strip()
            if not text:
                raise DatasetFormatError(f"显式指定的选项字段 {key} 为空。")
            values.append(text)
        return [(LETTER_SET[index], text) for index, text in enumerate(values)]

    if explicit_options_field:
        return _normalize_options_container(row.get(explicit_options_field))

    # 常见的独立列模式
    for keys in (
        [f"opt_{letter}" for letter in LETTER_SET],
        [f"option_{letter}" for letter in LETTER_SET],
        [f"op{letter.lower()}" for letter in LETTER_SET],
        [f"opa", "opb", "opc", "opd", "ope", "opf"],
        ["ending0", "ending1", "ending2", "ending3", "ending4", "ending5"],
    ):
        values = [str(row.get(key) or "").strip() for key in keys]
        values = [value for value in values if value]
        if len(values) >= 2:
            return [(LETTER_SET[index], text) for index, text in enumerate(values)]

    # 常见的容器字段模式
    for key in ("options", "choices", "endings", "candidates"):
        if key in row:
            options = _normalize_options_container(row.get(key))
            if options:
                return options

    raise DatasetFormatError(f"无法自动识别选项字段，可手动指定 --options-field 或 --option-fields。字段为：{sorted(row.keys())}")



def _normalize_options_container(container: Any) -> List[Tuple[str, str]]:
    """把 list / dict / 嵌套结构统一为 [(A, text), ...]。"""
    if container is None:
        return []

    # 形如 ["A", "B", ...]
    if isinstance(container, (list, tuple)):
        if not container:
            return []
        if all(isinstance(item, str) for item in container):
            return [(LETTER_SET[index], str(item).strip()) for index, item in enumerate(container) if str(item).strip()]
        normalized: List[Tuple[str, str]] = []
        for index, item in enumerate(container):
            if isinstance(item, dict):
                text = str(item.get("text") or item.get("value") or item.get("option") or "").strip()
                label = str(item.get("label") or item.get("id") or LETTER_SET[index]).strip().upper()
                if text:
                    normalized.append((label if label in LETTER_SET else LETTER_SET[index], text))
        if normalized:
            return normalized

    if isinstance(container, dict):
        # 形如 {"label": [...], "text": [...]}。
        labels = container.get("label")
        texts = container.get("text")
        if isinstance(labels, list) and isinstance(texts, list) and len(labels) == len(texts):
            pairs = []
            for index, (label, text) in enumerate(zip(labels, texts)):
                label_text = str(label).strip().upper() or LETTER_SET[index]
                option_text = str(text).strip()
                if option_text:
                    pairs.append((label_text if label_text in LETTER_SET else LETTER_SET[index], option_text))
            if pairs:
                return pairs

        # 形如 {"A": "...", "B": "..."} 或 {"0": "...", ...}
        keys = list(container.keys())
        if all(str(key).strip().upper() in LETTER_SET for key in keys):
            ordered = sorted(((str(key).strip().upper(), str(value).strip()) for key, value in container.items()), key=lambda item: LETTER_SET.index(item[0]))
            return [(label, text) for label, text in ordered if text]
        if all(str(key).isdigit() for key in keys):
            ordered_numeric = sorted(((int(key), str(value).strip()) for key, value in container.items()), key=lambda item: item[0])
            return [(LETTER_SET[index], text) for index, (_, text) in enumerate(ordered_numeric) if text]

    return []



def _extract_answer(
    row: Dict[str, Any],
    options: List[Tuple[str, str]],
    *,
    explicit_field: Optional[str],
    answer_idx_base: Optional[int],
) -> Tuple[Optional[str], Optional[str], Optional[int]]:
    """从原始样本中提取标准答案。"""
    candidate_keys = [explicit_field] if explicit_field else [
        "answer_idx",
        "answer",
        "label",
        "cop",
        "target",
        "gold",
        "correct_option",
        "output",
    ]

    raw_value: Any = None
    for key in candidate_keys:
        if not key:
            continue
        if key in row and row.get(key) not in (None, ""):
            raw_value = row.get(key)
            break

    if raw_value is None:
        return None, None, None

    if isinstance(raw_value, str):
        text = raw_value.strip()
        if text.upper() in LETTER_SET:
            letter = text.upper()
            return letter, _gold_text_for_letter(letter, options), _index_for_letter(letter)
        if text.isdigit() or (text.startswith("-") and text[1:].isdigit()):
            return _answer_from_index_value(int(text), options, answer_idx_base)
        for letter, option_text in options:
            if option_text.strip() == text:
                return letter, option_text, _index_for_letter(letter)
        return None, text, None

    if isinstance(raw_value, (int, float)):
        return _answer_from_index_value(int(raw_value), options, answer_idx_base)

    return None, str(raw_value), None



def _answer_from_index_value(
    value: int,
    options: List[Tuple[str, str]],
    answer_idx_base: Optional[int],
) -> Tuple[Optional[str], Optional[str], Optional[int]]:
    """把 index 风格答案转为字母。"""
    candidate_indices: List[int] = []
    if answer_idx_base is not None:
        candidate_indices.append(value - answer_idx_base)
    else:
        candidate_indices.extend([value, value - 1])

    for index in candidate_indices:
        if 0 <= index < len(options):
            return options[index][0], options[index][1], index
    return None, None, None



def _gold_text_for_letter(letter: str, options: List[Tuple[str, str]]) -> Optional[str]:
    """根据字母获取对应选项文本。"""
    for option_letter, option_text in options:
        if option_letter == letter:
            return option_text
    return None



def _index_for_letter(letter: str) -> Optional[int]:
    """把 A-F 转成 0-based index。"""
    if letter not in LETTER_SET:
        return None
    return LETTER_SET.index(letter)
