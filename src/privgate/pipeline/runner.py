"""旧 `runner.py` 的兼容包装器。"""

from __future__ import annotations

from ..config import Config
from .service import PrivGateService


class SessionPrivacyRunner:
    """兼容旧 runner 接口。"""

    def __init__(
        self, *, model=None, profile="P0", trace_dir=None, rewrite_mode=None
    ):
        self._service = PrivGateService(
            config=Config.from_overrides(
                model=model,
                profile=profile,
                trace_dir=trace_dir,
                rewrite_mode=rewrite_mode,
            )
        )

    def run_turn(self, text: str, *, session_id: str = "default"):
        return self._service.process_turn(text, session_id=session_id).model_dump(mode="json")

    def get_session_state(self, session_id: str = "default"):
        return self._service.get_session_state(session_id).model_dump(mode="json")

    def reset_session(self, session_id: str = "default"):
        self._service.reset_session(session_id)
