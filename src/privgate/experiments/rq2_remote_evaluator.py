"""Frozen remote answer-model client for RQ2 downstream tasks."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import requests


@dataclass(slots=True)
class OpenAITextEvaluator:
    model: str
    api_base: str
    api_key: str
    temperature: float
    system_prompt: str | None
    max_tokens: int
    timeout_s: int = 300
    max_retries: int = 3
    retry_delay_s: float = 2.0

    def complete(self, prompt: str) -> dict[str, Any]:
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": prompt})
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        started = time.perf_counter()
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = requests.post(
                    f"{self.api_base.rstrip('/')}/chat/completions",
                    json=payload,
                    headers=headers,
                    timeout=self.timeout_s,
                )
                response.raise_for_status()
                raw_response = response.json()
                answer = str(
                    raw_response.get("choices", [{}])[0]
                    .get("message", {})
                    .get("content", "")
                    or ""
                ).strip()
                if not answer:
                    raise RuntimeError("remote answer model returned empty content")
                usage = raw_response.get("usage") or {}
                return {
                    "answer": answer,
                    "latency_s": round(time.perf_counter() - started, 6),
                    "usage": {
                        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                        "completion_tokens": int(usage.get("completion_tokens") or 0),
                        "total_tokens": int(usage.get("total_tokens") or 0),
                    },
                    "model": self.model,
                    "retry_count": attempt,
                    "raw_response": raw_response,
                }
            except Exception as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    break
                time.sleep(self.retry_delay_s * (2**attempt))
        raise RuntimeError(f"remote answer model failed: {last_error}")
