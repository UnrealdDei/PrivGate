"""处理 LLM JSON 输出的小工具。"""

from __future__ import annotations

import json
from collections.abc import Callable
from time import perf_counter
from typing import Any, TypeVar

from ..clients import LLMClient
from ..models import LLMCallTrace

T = TypeVar("T")


class JsonParseError(ValueError):
    """当 LLM 没有返回合法 JSON 时抛出。"""


class StageOutputError(ValueError):
    """一个模型阶段在一次纠错后仍未通过本地校验。"""

    def __init__(self, message: str, trace: LLMCallTrace):
        super().__init__(message)
        self.trace = trace


def run_validated_stage(
    client: LLMClient,
    prompt: str,
    *,
    stage: str,
    prompt_version: str,
    validator: Callable[[str], T],
    max_attempts: int = 2,
) -> tuple[T, LLMCallTrace]:
    """调用并校验一个阶段；失败时只做一次短格式纠错。"""
    if max_attempts < 1:
        raise ValueError("max_attempts 必须至少为 1。")

    raw_outputs: list[str] = []
    validation_errors: list[str] = []
    latency_ms = 0.0
    current_prompt = prompt
    runtime_metadata = trace_metadata(client)

    for attempt in range(1, max_attempts + 1):
        raw_output: str | None = None
        started = perf_counter()
        try:
            raw_output = client.generate(current_prompt)
            raw_outputs.append(raw_output)
            value = validator(raw_output)
        except Exception as exc:
            latency_ms += (perf_counter() - started) * 1000.0
            validation_errors.append(f"{type(exc).__name__}: {exc}")
            trace = LLMCallTrace(
                stage=stage,
                prompt_version=prompt_version,
                **runtime_metadata,
                attempts=attempt,
                latency_ms=round(latency_ms, 3),
                raw_outputs=raw_outputs,
                validation_errors=validation_errors,
            )
            if attempt == max_attempts:
                error_summary = " | ".join(validation_errors)
                raise StageOutputError(
                    f"{stage} 在 {attempt} 次尝试后仍未通过校验：{error_summary}",
                    trace,
                ) from exc
            current_prompt = (
                _build_repair_prompt(prompt, raw_output, validation_errors[-1])
                if raw_output is not None
                else prompt
            )
            continue

        latency_ms += (perf_counter() - started) * 1000.0
        return value, LLMCallTrace(
            stage=stage,
            prompt_version=prompt_version,
            **runtime_metadata,
            attempts=attempt,
            latency_ms=round(latency_ms, 3),
            raw_outputs=raw_outputs,
            validation_errors=validation_errors,
        )

    raise AssertionError("unreachable")


def trace_metadata(client: LLMClient) -> dict[str, object]:
    """读取真实客户端上可审计的模型与解码配置。"""
    config = getattr(client, "config", None)
    if config is None:
        return {}
    return {
        "model": str(getattr(config, "model", "") or ""),
        "seed": getattr(config, "seed", None),
        "temperature": getattr(config, "temperature", None),
    }


def _build_repair_prompt(original_prompt: str, raw_output: str, error: str) -> str:
    """要求模型重新执行同一任务，只纠正结构和约束错误。"""
    return f"""### PRIVGATE_STAGE_REPAIR_V1 ###
上一输出未通过本地格式校验。请重新执行原分析任务，只返回符合原 schema 的 JSON。
不要解释，也不要回答用户任务。
所有 text/entity 字段必须从原文逐字复制；禁止纠正拼写、变换词形、翻译或同义改写。
校验错误：{error[:500]}
上一输出：<<<{raw_output[-2000:]}>>>
原分析指令：
{original_prompt}
"""


def _strip_code_fence(text: str) -> str:
    """移除常见的 Markdown 代码块围栏。"""
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines:
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return cleaned


def parse_llm_json(text: str) -> Any:
    """尽量稳健地从 LLM 文本中取出第一个 JSON 对象或数组。"""
    cleaned = _strip_code_fence(text)
    if not cleaned:
        raise JsonParseError("LLM 返回了空字符串，无法解析 JSON。")

    for candidate in (cleaned, _slice_json(cleaned, "{", "}"), _slice_json(cleaned, "[", "]")):
        if not candidate:
            continue
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    raise JsonParseError(f"无法从以下内容解析 JSON：{text[:500]}")


def _slice_json(text: str, left: str, right: str) -> str:
    """按首尾括号截取潜在 JSON 片段。"""
    start = text.find(left)
    end = text.rfind(right)
    if start < 0 or end < 0 or end <= start:
        return ""
    return text[start : end + 1]
