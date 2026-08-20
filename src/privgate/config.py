"""运行时配置。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

_ENV_KEYS = {
    "PRIVGATE_MODEL",
    "PRIVGATE_OLLAMA_BASE_URL",
    "PRIVGATE_API_BASE",
    "PRIVGATE_API_KEY",
    "PRIVGATE_TEMPERATURE",
    "PRIVGATE_SEED",
    "PRIVGATE_NUM_CTX",
    "PRIVGATE_TIMEOUT_S",
    "PRIVGATE_PROFILE",
    "PRIVGATE_TRACE_DIR",
    "PRIVGATE_MAX_ENUM_SIZE",
    "PRIVGATE_THINKING",
    "PRIVGATE_REWRITE_MODE",
    # 评测模型环境变量
    "EVAL_MODEL",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "OPENAI_TIMEOUT",
    # 三方案对比实验环境变量
    "OLLAMA_BASE_URL",
    "PROTECT_MODEL",
    "CP_MODEL",
    "PAPILLON_MODEL",
    "PROFILE",
    "CP_PROMPT_TEMPLATE",
    "CP_EXPERIMENT",
    "OUTPUT_DIR",
    "EVAL_TIMEOUT_S",
    "EVAL_API_MAX_RETRIES",
    "EVAL_API_RETRY_DELAY",
}



def _load_dotenv() -> None:
    """读取 .env 文件，但不覆盖已有环境变量。"""
    try:
        from dotenv import load_dotenv

        load_dotenv(override=False)
        return
    except Exception:
        pass

    env_path = Path.cwd() / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key not in _ENV_KEYS:
            continue
        os.environ.setdefault(key, value.strip().strip('"').strip("'"))


_load_dotenv()



def _get_bool(name: str, default: bool) -> bool:
    """读取布尔型环境变量。"""
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


def _derive_openai_compat_base(ollama_base_url: str) -> str:
    """把 Ollama 服务地址规范化为 OpenAI 兼容入口。"""
    base = (ollama_base_url or "").rstrip("/")
    if not base:
        return ""
    if base.endswith("/v1"):
        return base
    return f"{base}/v1"


def _normalize_rewrite_mode(value: str) -> str:
    mode = value.strip().lower()
    if mode not in {"llm", "mask"}:
        raise ValueError("rewrite_mode 必须是 'llm' 或 'mask'。")
    return mode


@dataclass(slots=True)
class Config:
    """项目级配置对象。"""

    model: str = os.getenv("PRIVGATE_MODEL", "gemma4:e4b")
    ollama_base_url: str = os.getenv("PRIVGATE_OLLAMA_BASE_URL", "http://localhost:11434")
    api_base: Optional[str] = os.getenv("PRIVGATE_API_BASE") or _derive_openai_compat_base(
        os.getenv("PRIVGATE_OLLAMA_BASE_URL", "http://localhost:11434")
    )
    api_key: Optional[str] = os.getenv("PRIVGATE_API_KEY")
    temperature: float = float(os.getenv("PRIVGATE_TEMPERATURE", "0.0"))
    seed: int = int(os.getenv("PRIVGATE_SEED", "42"))
    num_ctx: int = int(os.getenv("PRIVGATE_NUM_CTX", "8192"))
    timeout_s: int = int(os.getenv("PRIVGATE_TIMEOUT_S", "120"))
    profile: str = os.getenv("PRIVGATE_PROFILE", "P0")
    trace_dir: str = os.getenv("PRIVGATE_TRACE_DIR", "./runs")
    max_enum_size: int = int(os.getenv("PRIVGATE_MAX_ENUM_SIZE", "18"))
    thinking: bool = _get_bool("PRIVGATE_THINKING", True)
    rewrite_mode: str = os.getenv("PRIVGATE_REWRITE_MODE", "mask")

    # 评测模型配置
    eval_model: str = os.getenv("EVAL_MODEL", "")
    eval_api_base: str = os.getenv("OPENAI_BASE_URL", "")
    eval_api_key: str = os.getenv("OPENAI_API_KEY", "")
    eval_timeout: int = int(os.getenv("OPENAI_TIMEOUT", "120"))

    def __post_init__(self) -> None:
        self.rewrite_mode = _normalize_rewrite_mode(self.rewrite_mode)

    @property
    def use_openai_compat(self) -> bool:
        """是否使用 OpenAI 兼容接口。"""
        return bool(self.api_base)

    @property
    def has_eval_config(self) -> bool:
        """是否配置了评测模型。"""
        return bool(self.eval_model and self.eval_api_base and self.eval_api_key)

    @classmethod
    def from_overrides(
        cls,
        *,
        model: Optional[str] = None,
        profile: Optional[str] = None,
        trace_dir: Optional[str] = None,
        api_base: Optional[str] = None,
        api_key: Optional[str] = None,
        rewrite_mode: str | None = None,
    ) -> "Config":
        """按需覆盖局部字段，生成新配置。"""
        cfg = cls()
        if model:
            cfg.model = model
        if profile:
            cfg.profile = profile
        if trace_dir:
            cfg.trace_dir = trace_dir
        if api_base:
            cfg.api_base = api_base
        if api_key:
            cfg.api_key = api_key
        if rewrite_mode is not None:
            cfg.rewrite_mode = _normalize_rewrite_mode(rewrite_mode)
        return cfg
