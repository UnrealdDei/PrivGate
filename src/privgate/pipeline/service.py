"""面向 CLI / API 的高层服务封装。"""

from __future__ import annotations

from ..clients import LLMClient, OllamaClient, OpenAICompatClient
from ..config import Config
from ..models import SessionState, TurnResult
from ..stages import (
    PrivacyEntityExtractor,
    RelatedSelector,
    RelatedUtilityScorer,
    RewriteEngine,
    RiskAssessor,
    TaskInterpreter,
    UtilitySlotAssessor,
)
from .trace_store import TraceStore
from .turn_processor import TurnProcessor


class PrivGateService:
    """对外提供单轮处理、会话读取与会话重置。"""

    def __init__(
        self,
        config: Config | None = None,
        client: LLMClient | None = None,
        verbose: bool = False,
    ):
        self.config = config or Config()
        self.client = client or self._create_client(verbose=verbose)
        self.trace_store = TraceStore(self.config.trace_dir)
        self.risk_assessor = RiskAssessor(self.config)
        self.processor = TurnProcessor(
            task_interpreter=TaskInterpreter(self.client),
            entity_extractor=PrivacyEntityExtractor(),
            utility_assessor=UtilitySlotAssessor(self.client),
            utility_scorer=RelatedUtilityScorer(),
            risk_assessor=self.risk_assessor,
            selector=RelatedSelector(self.config, self.risk_assessor),
            rewrite_engine=RewriteEngine(self.client, mode=self.config.rewrite_mode),
            trace_store=self.trace_store,
            profile_name=self.config.profile,
        )
        self.sessions: dict[str, SessionState] = {}

    def _create_client(self, verbose: bool = False) -> LLMClient:
        """根据配置创建 LLM 客户端。"""
        if self.config.use_openai_compat:
            return OpenAICompatClient(
                config=self.config,
                api_base=self.config.api_base,
                api_key=self.config.api_key,
                verbose=verbose,
            )
        return OllamaClient(self.config, verbose=verbose)

    def process_turn(
        self,
        text: str,
        *,
        session_id: str = "default",
        session_state: dict | SessionState | None = None,
    ) -> TurnResult:
        """处理一轮输入，并持久化到内存会话。"""
        state = self._resolve_state(session_id, session_state)
        result = self.processor.process(text, session_id=session_id, session_state=state)
        self.sessions[session_id] = result.session_state
        return result

    def get_session_state(self, session_id: str = "default") -> SessionState:
        """读取内存中的会话状态。"""
        return self.sessions.get(session_id, SessionState())

    def reset_session(self, session_id: str = "default") -> None:
        """删除指定会话的状态。"""
        self.sessions.pop(session_id, None)

    def _resolve_state(
        self,
        session_id: str,
        session_state: dict | SessionState | None,
    ) -> SessionState:
        """统一把外部传入状态转为 `SessionState`。"""
        if isinstance(session_state, SessionState):
            return session_state
        if isinstance(session_state, dict):
            return SessionState.model_validate(session_state)
        return self.sessions.get(session_id, SessionState())
