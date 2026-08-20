"""FastAPI 应用工厂。"""

from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel

from ..pipeline.service import PrivGateService


class TurnRequest(BaseModel):
    """API 请求体。"""

    text: str
    session_id: str = "default"


class TurnResponse(BaseModel):
    """API 响应体。"""

    final_text: str = ""
    conflict: bool = False
    blocked_message: str = ""
    trace_dir: str = ""



def create_app(service: PrivGateService | None = None) -> FastAPI:
    """创建 FastAPI 应用。"""
    app = FastAPI(title="PRIVGATE Refactored")
    runtime = service or PrivGateService()

    @app.get("/health")
    def health() -> dict:
        return {"ok": True}

    @app.post("/sanitize", response_model=TurnResponse)
    def sanitize(payload: TurnRequest) -> TurnResponse:
        result = runtime.process_turn(payload.text, session_id=payload.session_id)
        return TurnResponse(
            final_text=result.final_text,
            conflict=result.conflict,
            blocked_message=result.blocked_message,
            trace_dir=result.trace_dir,
        )

    @app.post("/sessions/{session_id}/reset")
    def reset_session(session_id: str) -> dict:
        runtime.reset_session(session_id)
        return {"ok": True, "session_id": session_id}

    return app
