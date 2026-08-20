"""文本与 trace 相关的小工具。"""

from __future__ import annotations

import re
from typing import Iterable, List



def dedupe_preserve_order(items: Iterable[str]) -> List[str]:
    """去重但保持原有顺序。"""
    seen = set()
    output: List[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        output.append(item)
    return output



def safe_session_slug(session_id: str) -> str:
    """把 session_id 转成适合文件夹命名的形式。"""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", session_id or "default")
    return cleaned or "default"
