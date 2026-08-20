"""核心数据模型。"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class TaskDomain(StrEnum):
    """任务领域枚举。"""

    医疗 = "医疗"
    金融 = "金融"
    法律 = "法律"
    技术 = "技术"
    教育 = "教育"
    政务 = "政务"
    通用 = "通用"


class Relevance(StrEnum):
    """原子项与任务的关系。"""

    MUST = "MUST"
    RELATED = "RELATED"
    IRRELEVANT = "IRRELEVANT"


class EntityCategory(StrEnum):
    """隐私实体大类。"""

    DIRECT = "直接标识符"
    QUASI = "可链接标识符"
    SENSITIVE = "敏感属性"


class AtomicOrigin(StrEnum):
    """原子项来源。"""

    ORIGINAL = "原始"
    DERIVED = "派生"
    HISTORY = "历史"


class SimplifiedTaskCard(BaseModel):
    """5.1 阶段输出。"""

    model_config = ConfigDict(extra="ignore")

    task_domain: TaskDomain = TaskDomain.通用
    task_summary: str = ""
    requirements: List[str] = Field(default_factory=list)

    @classmethod
    def from_llm_payload(cls, payload: Dict[str, Any]) -> "SimplifiedTaskCard":
        """把中文字段的 JSON 转为内部模型。"""
        raw_domain = payload.get("task_domain", payload.get("任务领域", TaskDomain.通用))
        try:
            task_domain = TaskDomain(raw_domain)
        except (TypeError, ValueError):
            task_domain = TaskDomain.通用
        return cls(
            task_domain=task_domain,
            task_summary=str(payload.get("task_summary", payload.get("任务摘要", "")) or ""),
            requirements=list(payload.get("requirements", payload.get("需求条件", [])) or []),
        )

    def to_llm_payload(self) -> Dict[str, Any]:
        """把内部模型还原为提示词使用的中文字段。"""
        return {
            "任务领域": self.task_domain.value,
            "任务摘要": self.task_summary,
            "需求条件": list(self.requirements),
        }


class PrivacyEntity(BaseModel):
    """5.2 阶段输出的隐私实体。"""

    model_config = ConfigDict(extra="ignore")

    entity_id: str
    text: str
    category: EntityCategory
    subtype: str
    start_char: int = 0
    end_char: int = 0


class LLMCallTrace(BaseModel):
    """一次逻辑 SLM 阶段的本地审计记录。"""

    model_config = ConfigDict(extra="forbid")

    stage: str
    prompt_version: str
    model: str = ""
    seed: int | None = None
    temperature: float | None = None
    attempts: int = 1
    latency_ms: float = 0.0
    raw_outputs: list[str] = Field(default_factory=list)
    validation_errors: list[str] = Field(default_factory=list)
    fallback_reason: str | None = None


class TaskEntityAnalysis(BaseModel):
    """Call A 联合产生的 TaskCard、隐私实体和调用记录。"""

    model_config = ConfigDict(extra="forbid")

    taskcard: SimplifiedTaskCard
    entities: list[PrivacyEntity] = Field(default_factory=list)
    trace: LLMCallTrace


class AtomicItem(BaseModel):
    """5.3 阶段产出的原子项。"""

    model_config = ConfigDict(extra="ignore")

    atomic_id: str
    source_entity_ids: List[str] = Field(default_factory=list)
    text: str
    category: EntityCategory
    subtype: str
    family: str = "OTHER"
    relevance: Relevance
    marginal_utility: int | None = None
    origin: AtomicOrigin = AtomicOrigin.ORIGINAL
    notes: str = ""


class AtomicAssessment(BaseModel):
    """Call B 生成的原子项及其本地审计记录。"""

    model_config = ConfigDict(extra="forbid")

    items: List[AtomicItem] = Field(default_factory=list)
    trace: LLMCallTrace


class RelatedScore(BaseModel):
    """RELATED 项的最终 utility 分数。"""

    model_config = ConfigDict(extra="ignore")

    entity_id: str
    value: float = 0.0
    breakdown: Dict[str, float] = Field(default_factory=dict)


class PolicyProfile(BaseModel):
    """隐私预算配置。"""

    model_config = ConfigDict(extra="ignore")

    name: str = "P0"
    tau_I: float = 4.5
    tau_H: float = 2.5
    bucket_I: List[float] = Field(default_factory=lambda: [1.0, 2.5, 4.5, 6.5, 8.5])
    bucket_H: List[float] = Field(default_factory=lambda: [0.5, 1.5, 3.0, 5.0])


class RiskBreakdown(BaseModel):
    """连续风险计算结果。"""

    model_config = ConfigDict(extra="ignore")

    raw_identifiability: float = 0.0
    raw_harm: float = 0.0
    exact_identifiability: Optional[float] = Field(default=None, exclude=True)
    exact_harm: Optional[float] = Field(default=None, exclude=True)
    identifiability_level: str = "I0"
    harm_level: str = "P0"
    family_presence: Dict[str, int] = Field(default_factory=dict)
    detail: Dict[str, Any] = Field(default_factory=dict)


class LedgerEntry(BaseModel):
    """会话中已经被释放到云端的隐私账本项。"""

    model_config = ConfigDict(extra="ignore")

    ledger_id: str
    text: str
    category: EntityCategory
    subtype: str
    family: str
    source_turn: int
    keep_reason: str
    source_entity_ids: List[str] = Field(default_factory=list)


class SessionState(BaseModel):
    """多轮会话状态。"""

    model_config = ConfigDict(extra="ignore")

    turn_index: int = 0
    ledger: List[LedgerEntry] = Field(default_factory=list)
    last_risk: Optional[RiskBreakdown] = None


class SelectionPlan(BaseModel):
    """5.4 选择结果。"""

    model_config = ConfigDict(extra="ignore")

    conflict: bool = False
    conflict_reason: str = ""
    blocked_message: str = ""
    selected_related_ids: List[str] = Field(default_factory=list)
    deleted_related_ids: List[str] = Field(default_factory=list)
    objective: float = 0.0
    raw_utility: float = 0.0
    normalized_utility: float = 0.0
    delta_identifiability: float = 0.0
    delta_harm: float = 0.0
    budget_cost: float = 0.0
    slack_identifiability: float = 0.0
    slack_harm: float = 0.0
    search_mode: str = "empty"
    candidate_count: int = 0
    visited_nodes: int = 0
    evaluated_subsets: int = 0
    budget_pruned: int = 0
    bound_pruned: int = 0
    tie_break: Dict[str, Any] = Field(default_factory=dict)
    risk_with_must: RiskBreakdown = Field(default_factory=RiskBreakdown)
    risk_after_selection: RiskBreakdown = Field(default_factory=RiskBreakdown)
    candidate_scores: Dict[str, float] = Field(default_factory=dict)


class RewriteDirective(BaseModel):
    """单次语义重写用的编辑指令。"""

    model_config = ConfigDict(extra="ignore")

    source_entity_id: str
    source_text: str
    start_char: int
    end_char: int
    mode: str
    target_text: str = ""
    notes: str = ""


class RewriteOutcome(BaseModel):
    """一次语义重写的结果及其调用记录。"""

    model_config = ConfigDict(extra="forbid")

    final_text: str
    directives: List[RewriteDirective] = Field(default_factory=list)
    trace: LLMCallTrace


class StageMetrics(BaseModel):
    """单轮流水线实际发生的模型调用与阶段耗时。"""

    model_config = ConfigDict(extra="forbid")

    analysis_calls: int = 0
    rewrite_calls: int = 0
    retry_calls: int = 0
    total_latency_ms: float = 0.0
    stage_latency_ms: Dict[str, float] = Field(default_factory=dict)


class TurnResult(BaseModel):
    """一次处理的完整结果。"""

    model_config = ConfigDict(extra="ignore")

    session_id: str
    turn_index: int
    input_text: str
    final_text: str = ""
    conflict: bool = False
    conflict_reason: str = ""
    blocked_message: str = ""
    taskcard: SimplifiedTaskCard = Field(default_factory=SimplifiedTaskCard)
    entities: List[PrivacyEntity] = Field(default_factory=list)
    atomic_items: List[AtomicItem] = Field(default_factory=list)
    must_items: List[AtomicItem] = Field(default_factory=list)
    selected_related_items: List[AtomicItem] = Field(default_factory=list)
    deleted_items: List[AtomicItem] = Field(default_factory=list)
    related_scores: Dict[str, float] = Field(default_factory=dict)
    risk_with_must: RiskBreakdown = Field(default_factory=RiskBreakdown)
    risk_after_selection: RiskBreakdown = Field(default_factory=RiskBreakdown)
    selection_plan: SelectionPlan = Field(default_factory=SelectionPlan)
    rewrite_plan: List[RewriteDirective] = Field(default_factory=list)
    call_a_trace: Optional[LLMCallTrace] = None
    call_b_trace: Optional[LLMCallTrace] = None
    rewrite_trace: Optional[LLMCallTrace] = None
    stage_metrics: StageMetrics = Field(default_factory=StageMetrics)
    trace_dir: str = ""
    session_state: SessionState = Field(default_factory=SessionState)
