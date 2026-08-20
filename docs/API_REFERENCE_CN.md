# API 与核心接口说明

本文只记录当前活动管线。CLI、Web API 与实验脚本均通过
`PrivGateService.process_turn` 使用同一在线实现，不需要离线预处理。

## 1. `privgate.pipeline.service.PrivGateService`

### `__init__(config: Config | None = None, client: LLMClient | None = None, verbose: bool = False)`

创建服务并装配两次分析调用、确定性风险模块、选择器和可选重写阶段。

### `process_turn(text: str, *, session_id: str = "default", session_state: dict | SessionState | None = None) -> TurnResult`

处理一轮文本并更新内存会话。无隐私实体时只执行 Call A；有隐私实体时执行
Call A 和 Call B。存在删除项时，`llm` 重写模式额外调用一次模型，`mask` 模式不增加
模型调用。分析纠错重试单独计数。

### `get_session_state(session_id: str = "default") -> SessionState`

读取指定会话的累计 ledger。

### `reset_session(session_id: str = "default") -> None`

重置指定会话。

## 2. 两次分析调用

### `TaskInterpreter.extract(text: str) -> TaskEntityAnalysis`

Call A 一次返回 `SimplifiedTaskCard`、与任务相关性无关的全部隐私实体，以及
`LLMCallTrace`。实体 ID 和原文位置由宿主程序稳定生成。只有在原文中存在唯一的
大小写等价片段时才恢复为精确原文；格式明确的邮箱和含 10--15 位数字的电话号码
由确定性高精度规则补齐，不增加模型调用。同类型的截短或包含式跨度合并到唯一完整
模式跨度；精确模式跨度会纠正错误 subtype；额外的跨类型重叠视为无效输出。

### `PrivacyEntityExtractor.extract(analysis: TaskEntityAnalysis) -> list[PrivacyEntity]`

确定性适配器，不调用模型；返回 Call A 已校验的实体。

### `UtilitySlotAssessor.assess(text: str, taskcard: SimplifiedTaskCard, entities: list[PrivacyEntity]) -> AtomicAssessment`

Call B 一次完成条件原子化、`MUST / RELATED / IRRELEVANT` 三分类，以及 RELATED
的 1、2、3 级任务内边际效用。宿主程序校验来源覆盖、原文约束、标签/效用不变量，
并按 NFKC、casefold 和空白规范化后的精确事实键去重。4B 模型偶发输出的精确字符
串 `"1" / "2" / "3"` 会被规范化为整数；其他字符串或越界值仍拒绝。

### `RelatedUtilityScorer.score(related_items: list[AtomicItem]) -> list[RelatedScore]`

确定性地把 Call B 的 RELATED `marginal_utility` 转为选择器输入；不调用模型，
也不再计算旧版的三维效用或冗余项。

## 3. 风险与选择

### `RiskAssessor.assess(items: Iterable[AtomicItem | LedgerEntry], profile_name: str | None = None) -> RiskBreakdown`

按冻结配置计算确定性的身份链接支持 `I` 与敏感暴露 `H`，并输出可审计分解。

### `RiskAssessor.is_safe(items: Iterable[AtomicItem | LedgerEntry], profile_name: str | None = None) -> tuple[bool, RiskBreakdown]`

使用未舍入的 I/H 和部署 profile 的双轴硬阈值判断集合是否可行。

### `RiskAssessor.canonical_fact_key(item: AtomicItem | LedgerEntry) -> tuple[str, str, str] | None`

返回风险模块用于跨回合 ledger 去重的全局精确事实键。

### `RelatedSelector.select(history: list[LedgerEntry], must_items: list[AtomicItem], related_items: list[AtomicItem], related_scores: list[RelatedScore], profile_name: str) -> SelectionPlan`

先检查 `history + MUST` 是否越过双轴硬预算。候选数不超过 18 时，用与独立穷举
结果等价的精确 branch-and-bound 最大化
`J(Q) = Ubar(Q) * (1 - C(Q))`；超过 18 时使用相同目标的 forward greedy 部署
fallback。`SelectionPlan` 记录最终效用、风险增量、剩余预算成本、并列键和搜索计数。

## 4. 重写与审计

### `RewriteEngine.rewrite(text: str, entities: list[PrivacyEntity], keep_items: list[AtomicItem], delete_items: list[AtomicItem]) -> RewriteOutcome`

宿主程序按待删原子事实的原文字符串进行全局、大小写不敏感的匹配；同一事实在消息中
出现多次时全部屏蔽，重叠命中先合并。`rewrite_mode=mask` 直接输出 `[PRIVATE]` 屏蔽稿，
不调用模型。`rewrite_mode=llm`（默认）先用内部标记预屏蔽，再调用一次模型做必要的
流畅化；模型不接收待删除原值。

重写不是新的隐私决策点。宿主不再检查新增词、词序或保留事实，也不调用验证模型。
若模型调用异常、输出为空、仍含内部标记或重新引入待删事实，系统直接返回确定性
`[PRIVATE]` 屏蔽稿。该工程回退记录在 `fallback_reason` 中，但不会产生 conflict、置空
最终文本或阻止 ledger 更新。多义词和子串可能导致保守的过度屏蔽，这是该模式的工程局限。

每轮 trace 目录至少保存输入、Call A、可选 Call B、原子项、选择结果、重写计划、
可选 rewrite 原始输出、回退原因、耗时、最终文本和会话状态。分析失败关闭路径仍会
保存已有调用的原始输出和校验错误；rewrite 回退不属于失败关闭路径。
