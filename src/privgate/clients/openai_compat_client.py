"""OpenAI 兼容客户端。"""

from __future__ import annotations

import time
from typing import Protocol

import requests

from ..config import Config


class LLMClient(Protocol):
    """统一的 LLM 接口。"""

    def generate(self, prompt: str) -> str:
        """执行一次生成调用。"""


class OpenAICompatClient:
    """兼容 OpenAI Chat Completions 协议的客户端。"""

    def __init__(
        self,
        config: Config,
        api_base: str,
        api_key: str | None,
        verbose: bool = False,
    ):
        self.config = config
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.verbose = verbose

    def generate(self, prompt: str) -> str:
        """调用 OpenAI 兼容接口进行生成。"""
        if self.verbose:
            self._print_verbose_header(prompt)

        started = time.time()
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.config.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.config.temperature,
            "max_tokens": 4096,
        }

        response = requests.post(
            f"{self.api_base}/chat/completions",
            json=payload,
            headers=headers,
            timeout=self.config.timeout_s,
        )
        response.raise_for_status()
        data = response.json()
        content = (
            data.get("choices", [{}])[0]
            .get("message", {})
            .get("content", "")
        )
        content = content.strip()
        if not content:
            raise RuntimeError(f"OpenAI 兼容接口返回为空，耗时 {time.time() - started:.2f}s")

        if self.verbose:
            self._print_verbose_response(content)

        return content

    def _print_verbose_header(self, prompt: str) -> None:
        """打印 LLM 调用信息头部。"""
        print("\n" + "=" * 60)
        print("=== LLM CALL (OpenAI Compatible) ===")
        print(f"Model: {self.config.model}")
        print(f"API Base: {self.api_base}")
        print("\n--- PROMPT ---")
        print(prompt[:500] + "..." if len(prompt) > 500 else prompt)
        print("-" * 60)

    def _print_verbose_response(self, response: str) -> None:
        """打印 LLM 响应。"""
        print("\n--- RESPONSE ---")
        print(response[:500] + "..." if len(response) > 500 else response)
        print("=" * 60 + "\n")
