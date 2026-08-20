"""旧版 `level_o.py` 的兼容包装器。"""

from __future__ import annotations

from ..config import Config
from .service import PrivGateService


class OneStepPrivacyProtector:
    """兼容旧接口的轻量包装器。

    新实现已经迁移到 `privgate.pipeline.turn_processor.TurnProcessor`。
    """

    def __init__(self, llm=None, cfg=None):
        self._service = PrivGateService(config=cfg or Config(), client=llm)

    def run(self, text, *, session_state=None, session_id="default"):
        result = self._service.process_turn(text, session_id=session_id, session_state=session_state)
        return result.model_dump(mode="json")
