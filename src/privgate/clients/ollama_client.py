"""Ollama 客户端。"""

from __future__ import annotations

import sys
import time
from typing import Protocol

from ollama import Client

from ..config import Config


class LLMClient(Protocol):
    """统一的 LLM 接口。"""

    def generate(self, prompt: str) -> str:
        """执行一次生成调用。"""


class OllamaClient:
    """面向 Ollama 的轻量客户端。"""

    def __init__(self, config: Config, verbose: bool = False):
        self.config = config
        self.base_url = config.ollama_base_url.rstrip("/")
        self.verbose = verbose
        self.client = Client(host=self.base_url)

    def generate(self, prompt: str) -> str:
        """通过官方 Ollama SDK 调用本地模型。"""
        if self.verbose:
            self._print_verbose_header(prompt)

        response = self._generate_chat(prompt)

        if self.verbose:
            self._print_verbose_response(response)

        return response

    def _print_verbose_header(self, prompt: str) -> None:
        """打印 LLM 调用信息头部（处理编码问题）。"""
        print("\n" + "=" * 60)
        print("=== LLM CALL ===")
        print(f"Model: {self.config.model}")
        print("\n--- PROMPT ---")
        print(prompt.encode(sys.stdout.encoding, errors='replace').decode(sys.stdout.encoding))
        print("-" * 60)

    def _print_verbose_response(self, response: str) -> None:
        """打印 LLM 响应（处理编码问题）。"""
        print("\n--- RESPONSE ---")
        print(response.encode(sys.stdout.encoding, errors='replace').decode(sys.stdout.encoding))
        print("=" * 60 + "\n")

    def _generate_chat(self, prompt: str) -> str:
        """通过官方 Ollama SDK 访问本地模型。"""
        started = time.time()
        response = self.client.chat(
            model=self.config.model,
            messages=[{"role": "user", "content": prompt}],
            stream=False,
            think=False,
            options={
                "temperature": self.config.temperature,
                "seed": self.config.seed,
                "num_ctx": self.config.num_ctx,
            },
            keep_alive=None,
        )
        message = getattr(response, "message", None)
        content = getattr(message, "content", "") if message is not None else ""
        if not content.strip():
            raise RuntimeError(f"Ollama SDK 返回为空，耗时 {time.time() - started:.2f}s")
        return content
