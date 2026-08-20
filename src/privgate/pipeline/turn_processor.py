"""单轮处理主流程。"""

from __future__ import annotations

import hashlib
from time import perf_counter

from ..models import (
    AtomicItem,
    LedgerEntry,
    LLMCallTrace,
    PrivacyEntity,
    SelectionPlan,
    SessionState,
    SimplifiedTaskCard,
    StageMetrics,
    TurnResult,
)
from ..stages import (
    PrivacyEntityExtractor,
    RelatedSelector,
    RelatedUtilityScorer,
    RewriteEngine,
    RiskAssessor,
    TaskInterpreter,
    UtilitySlotAssessor,
)
from ..utils.json_utils import StageOutputError
from .trace_store import TraceStore


class TurnProcessor:
    """把各个阶段串起来执行一轮 PRIVGATE。"""

    def __init__(
        self,
        *,
        task_interpreter: TaskInterpreter,
        entity_extractor: PrivacyEntityExtractor,
        utility_assessor: UtilitySlotAssessor,
        utility_scorer: RelatedUtilityScorer,
        risk_assessor: RiskAssessor,
        selector: RelatedSelector,
        rewrite_engine: RewriteEngine,
        trace_store: TraceStore,
        profile_name: str,
    ):
        self.task_interpreter = task_interpreter
        self.entity_extractor = entity_extractor
        self.utility_assessor = utility_assessor
        self.utility_scorer = utility_scorer
        self.risk_assessor = risk_assessor
        self.selector = selector
        self.rewrite_engine = rewrite_engine
        self.trace_store = trace_store
        self.profile_name = profile_name

    def process(
        self,
        text: str,
        *,
        session_id: str,
        session_state: SessionState | None = None,
    ) -> TurnResult:
        """执行完整单轮流程，并更新 session state。"""
        turn_started = perf_counter()
        state = session_state or SessionState()
        state.turn_index += 1
        turn_dir = self.trace_store.create_turn_dir(session_id, state.turn_index)

        try:
            analysis = self.task_interpreter.extract(text)
        except StageOutputError as exc:
            return self._fail_closed(
                text=text,
                session_id=session_id,
                state=state,
                turn_dir=turn_dir,
                taskcard=SimplifiedTaskCard(),
                entities=[],
                call_a_trace=exc.trace,
                call_b_trace=None,
                turn_started=turn_started,
            )
        taskcard = analysis.taskcard
        entities = self.entity_extractor.extract(analysis)
        call_b_trace = None
        atomic_items = []
        if entities:
            try:
                assessment = self.utility_assessor.assess(text, taskcard, entities)
            except StageOutputError as exc:
                return self._fail_closed(
                    text=text,
                    session_id=session_id,
                    state=state,
                    turn_dir=turn_dir,
                    taskcard=taskcard,
                    entities=entities,
                    call_a_trace=analysis.trace,
                    call_b_trace=exc.trace,
                    turn_started=turn_started,
                )
            atomic_items = assessment.items
            call_b_trace = assessment.trace

        must_items = [item for item in atomic_items if item.relevance == "MUST"]
        related_items = [item for item in atomic_items if item.relevance == "RELATED"]
        irrelevant_items = [item for item in atomic_items if item.relevance == "IRRELEVANT"]

        related_scores = self.utility_scorer.score(related_items)
        selection_started = perf_counter()
        selection = self.selector.select(
            history=state.ledger,
            must_items=must_items,
            related_items=related_items,
            related_scores=related_scores,
            profile_name=self.profile_name,
        )
        selection_latency_ms = (perf_counter() - selection_started) * 1000.0

        selected_ids = set(selection.selected_related_ids)
        deleted_ids = set(selection.deleted_related_ids)
        selected_related = [
            item for item in related_items if item.atomic_id in selected_ids
        ]
        deleted_related = [
            item for item in related_items if item.atomic_id in deleted_ids
        ]
        deleted_items = deleted_related + irrelevant_items

        final_text = ""
        rewrite_plan = []
        rewrite_trace = None
        if not selection.conflict:
            keep_items = must_items + selected_related
            if deleted_items:
                rewrite = self.rewrite_engine.rewrite(text, entities, keep_items, deleted_items)
                final_text = rewrite.final_text
                rewrite_plan = rewrite.directives
                rewrite_trace = rewrite.trace
            else:
                final_text = text
            state.ledger = self._append_ledger(
                state.ledger,
                keep_items,
                state.turn_index,
            )
            state.last_risk = selection.risk_after_selection
        else:
            keep_items = []
            state.last_risk = selection.risk_with_must

        stage_latency_ms = {
            "call_a": analysis.trace.latency_ms,
            "selection": round(selection_latency_ms, 3),
        }
        if call_b_trace is not None:
            stage_latency_ms["call_b"] = call_b_trace.latency_ms
        if rewrite_trace is not None:
            stage_latency_ms["rewrite"] = rewrite_trace.latency_ms
        analysis_calls = analysis.trace.attempts + (
            call_b_trace.attempts if call_b_trace is not None else 0
        )
        rewrite_calls = rewrite_trace.attempts if rewrite_trace is not None else 0
        stage_metrics = StageMetrics(
            analysis_calls=analysis_calls,
            rewrite_calls=rewrite_calls,
            retry_calls=max(0, analysis.trace.attempts - 1)
            + (max(0, call_b_trace.attempts - 1) if call_b_trace is not None else 0),
            total_latency_ms=round((perf_counter() - turn_started) * 1000.0, 3),
            stage_latency_ms=stage_latency_ms,
        )

        result = TurnResult(
            session_id=session_id,
            turn_index=state.turn_index,
            input_text=text,
            final_text=final_text,
            conflict=selection.conflict,
            conflict_reason=selection.conflict_reason,
            blocked_message=selection.blocked_message,
            taskcard=taskcard,
            entities=entities,
            atomic_items=atomic_items,
            must_items=must_items,
            selected_related_items=selected_related,
            deleted_items=deleted_items,
            related_scores=selection.candidate_scores,
            risk_with_must=selection.risk_with_must,
            risk_after_selection=selection.risk_after_selection,
            selection_plan=selection,
            rewrite_plan=rewrite_plan,
            call_a_trace=analysis.trace,
            call_b_trace=call_b_trace,
            rewrite_trace=rewrite_trace,
            stage_metrics=stage_metrics,
            trace_dir=str(turn_dir),
            session_state=state,
        )
        self._write_trace(turn_dir, result)
        return result

    def _fail_closed(
        self,
        *,
        text: str,
        session_id: str,
        state: SessionState,
        turn_dir,
        taskcard: SimplifiedTaskCard,
        entities: list[PrivacyEntity],
        call_a_trace: LLMCallTrace,
        call_b_trace: LLMCallTrace | None,
        turn_started: float,
    ) -> TurnResult:
        """分析阶段一次纠错后仍失败时，保留审计信息并安全停止。"""
        traces = [call_a_trace] + ([call_b_trace] if call_b_trace is not None else [])
        stage_metrics = StageMetrics(
            analysis_calls=sum(trace.attempts for trace in traces),
            rewrite_calls=0,
            retry_calls=sum(max(0, trace.attempts - 1) for trace in traces),
            total_latency_ms=round((perf_counter() - turn_started) * 1000.0, 3),
            stage_latency_ms={trace.stage: trace.latency_ms for trace in traces},
        )
        failed_stage = traces[-1].stage
        conflict_reason = f"{failed_stage}_invalid_output"
        blocked_message = (
            "本地分析输出在一次格式纠错后仍未通过校验；本轮已安全停止，未继续发送或改写输入。"
        )
        selection_plan = SelectionPlan(
            conflict=True,
            conflict_reason=conflict_reason,
            blocked_message=blocked_message,
            search_mode="fail_closed",
        )
        result = TurnResult(
            session_id=session_id,
            turn_index=state.turn_index,
            input_text=text,
            final_text="",
            conflict=True,
            conflict_reason=conflict_reason,
            blocked_message=blocked_message,
            taskcard=taskcard,
            entities=entities,
            selection_plan=selection_plan,
            call_a_trace=call_a_trace,
            call_b_trace=call_b_trace,
            stage_metrics=stage_metrics,
            trace_dir=str(turn_dir),
            session_state=state,
        )
        self._write_trace(turn_dir, result)
        return result

    def _append_ledger(
        self,
        ledger: list[LedgerEntry],
        keep_items: list[AtomicItem],
        turn_index: int,
    ) -> list[LedgerEntry]:
        """把当前回合最终保留的项追加到账本。"""
        existing_keys = {
            self.risk_assessor.canonical_fact_key(entry)
            for entry in ledger
        }
        updated = list(ledger)
        for item in keep_items:
            key = self.risk_assessor.canonical_fact_key(item)
            if key is None:
                continue
            if key in existing_keys:
                continue
            updated.append(
                LedgerEntry(
                    ledger_id=self._stable_id(item.atomic_id, item.text, turn_index),
                    text=item.text,
                    category=item.category,
                    subtype=item.subtype,
                    family=item.family,
                    source_turn=turn_index,
                    keep_reason=item.relevance.value,
                    source_entity_ids=list(item.source_entity_ids),
                )
            )
            existing_keys.add(key)
        return updated

    @staticmethod
    def _stable_id(*parts: object) -> str:
        """生成短 ledger id。"""
        payload = "||".join(str(part) for part in parts)
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]

    def _write_trace(self, turn_dir, result: TurnResult) -> None:
        """将主要中间产物写入 trace 目录。"""
        self.trace_store.write_json(turn_dir, "input.json", {"text": result.input_text})
        if result.call_a_trace is not None:
            self.trace_store.write_json(
                turn_dir,
                "call_a.json",
                {
                    "taskcard": result.taskcard.model_dump(mode="json"),
                    "entities": [item.model_dump(mode="json") for item in result.entities],
                    "trace": result.call_a_trace.model_dump(mode="json"),
                },
            )
        if result.call_b_trace is not None:
            self.trace_store.write_json(
                turn_dir,
                "call_b.json",
                {
                    "items": [item.model_dump(mode="json") for item in result.atomic_items],
                    "trace": result.call_b_trace.model_dump(mode="json"),
                },
            )
        self.trace_store.write_json(
            turn_dir, "taskcard.json", result.taskcard.model_dump(mode="json")
        )
        self.trace_store.write_json(
            turn_dir,
            "entities.json",
            [item.model_dump(mode="json") for item in result.entities],
        )
        self.trace_store.write_json(
            turn_dir,
            "atomic_items.json",
            [item.model_dump(mode="json") for item in result.atomic_items],
        )
        self.trace_store.write_json(
            turn_dir,
            "selection.json",
            result.selection_plan.model_dump(mode="json"),
        )
        self.trace_store.write_json(
            turn_dir,
            "rewrite_plan.json",
            [directive.model_dump(mode="json") for directive in result.rewrite_plan],
        )
        if result.rewrite_trace is not None:
            self.trace_store.write_json(
                turn_dir,
                "rewrite.json",
                {
                    "final_text": result.final_text,
                    "trace": result.rewrite_trace.model_dump(mode="json"),
                },
            )
        self.trace_store.write_json(
            turn_dir,
            "timings.json",
            result.stage_metrics.model_dump(mode="json"),
        )
        self.trace_store.write_text(
            turn_dir,
            "sanitized_text.txt",
            result.final_text or result.blocked_message,
        )
        self.trace_store.write_json(
            turn_dir,
            "session_state.json",
            result.session_state.model_dump(mode="json"),
        )
