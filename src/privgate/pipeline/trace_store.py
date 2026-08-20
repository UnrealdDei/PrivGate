"""中间结果落盘工具。"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from ..utils.text_utils import safe_session_slug


class TraceStore:
    """把每一轮的中间产物写到 runs 目录，便于实验与审稿。"""

    def __init__(self, root_dir: str):
        self.root = Path(root_dir)
        self.root.mkdir(parents=True, exist_ok=True)

    def create_turn_dir(self, session_id: str, turn_index: int) -> Path:
        """为一次 turn 创建独立的 trace 目录。"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        turn_dir = self.root / safe_session_slug(session_id) / f"turn_{turn_index:04d}_{timestamp}"
        turn_dir.mkdir(parents=True, exist_ok=True)
        return turn_dir

    def write_json(self, turn_dir: Path, filename: str, payload: Any) -> None:
        """写入 JSON 文件。"""
        path = turn_dir / filename
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def write_text(self, turn_dir: Path, filename: str, payload: str) -> None:
        """写入普通文本文件。"""
        (turn_dir / filename).write_text(payload, encoding="utf-8")
