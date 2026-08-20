"""实验阶段使用的答题模型封装。"""

from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass
from typing import Optional, Protocol

import requests


class AnswerEvaluator(Protocol):
    """统一的答题模型接口。"""

    def answer(self, prompt: str) -> tuple[str, float]:
        """返回模型输出与耗时。"""


@dataclass(slots=True)
class OllamaAnswerEvaluator:
    """基于 Ollama 的答题模型。"""

    model: str
    base_url: str = "http://localhost:11434"
    temperature: float = 0.0
    seed: int = 42
    num_ctx: int = 8192
    timeout_s: int = 300
    thinking: bool = False

    def answer(self, prompt: str) -> tuple[str, float]:
        """优先走 HTTP，失败时回退到 `ollama run`。"""
        started = time.perf_counter()
        try:
            text = self._answer_http(prompt)
        except Exception:
            text = self._answer_cli(prompt)
        return text, time.perf_counter() - started

    def _answer_http(self, prompt: str) -> str:
        """通过 Ollama HTTP API 进行回答。"""
        response = requests.post(
            f"{self.base_url.rstrip('/')}/api/generate",
            json={
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": self.temperature,
                    "seed": self.seed,
                    "num_ctx": self.num_ctx,
                    "thinking": self.thinking,
                },
            },
            timeout=self.timeout_s,
        )
        response.raise_for_status()
        content = str(response.json().get("response") or "").strip()
        if not content:
            raise RuntimeError("Ollama HTTP 返回为空。")
        return content

    def _answer_cli(self, prompt: str) -> str:
        """通过 `ollama run` 进行回答。"""
        process = subprocess.run(
            ["ollama", "run", self.model],
            input=prompt.encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=self.timeout_s,
            check=False,
        )
        if process.returncode != 0:
            raise RuntimeError(process.stderr.decode("utf-8", "ignore"))
        content = process.stdout.decode("utf-8", "ignore").strip()
        if not content:
            raise RuntimeError("Ollama CLI 返回为空。")
        return content


@dataclass(slots=True)
class OpenAICompatAnswerEvaluator:
    """兼容 OpenAI Chat Completions 协议的答题模型。"""

    model: str
    api_base: str
    api_key: str
    timeout_s: int = 300
    max_retries: int = 3
    retry_delay_s: float = 2.0
    system_prompt: str = (
        "你是一位考试答题助手。请只输出一个大写字母作为答案（A/B/C/D/E/F），"
        "不要解释，不要输出额外文本。"
    )

    def answer(self, prompt: str) -> tuple[str, float]:
        """调用 OpenAI 兼容接口，并返回输出与耗时。"""
        started = time.perf_counter()
        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                headers = {
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                }
                payload = {
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.0,
                    "max_tokens": 32,
                }
                response = requests.post(
                    f"{self.api_base.rstrip('/')}/chat/completions",
                    json=payload,
                    headers=headers,
                    timeout=self.timeout_s,
                )
                response.raise_for_status()
                data = response.json()
                content = (
                    data.get("choices", [{}])[0]
                    .get("message", {})
                    .get("content", "")
                )
                text = str(content or "").strip()
                if not text:
                    raise RuntimeError("OpenAI 兼容接口返回为空。")
                return text, time.perf_counter() - started
            except Exception as exc:  # pragma: no cover - 依赖外部接口
                last_error = exc
                if attempt >= self.max_retries:
                    break
                time.sleep(self.retry_delay_s * (2 ** attempt))
        raise RuntimeError(f"OpenAI 兼容接口调用失败：{last_error}")
