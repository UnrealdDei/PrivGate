"""剩余双轴预算感知的 RELATED 子集选择。"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

from ..config import Config
from ..models import (
    AtomicItem,
    LedgerEntry,
    RelatedScore,
    Relevance,
    RiskBreakdown,
    SelectionPlan,
)
from .risk_assessor import RiskAssessor

_EPSILON = 1e-9
_EXACT_LIMIT = 18


@dataclass(slots=True)
class _Evaluation:
    ids: tuple[str, ...]
    utility: float
    normalized_utility: float
    delta_i: float
    delta_h: float
    cost: float
    objective: float
    risk: RiskBreakdown
    feasible: bool


class RelatedSelector:
    """在硬 I/H 预算内最大化保留效用比例与剩余预算比例的乘积。"""

    def __init__(
        self,
        config: Config,
        risk_assessor: RiskAssessor,
        *,
        disabled_axes: Iterable[str] = (),
    ):
        self.config = config
        self.risk_assessor = risk_assessor
        normalized_axes = {str(axis).strip().upper() for axis in disabled_axes}
        unknown_axes = normalized_axes - {"I", "H"}
        if unknown_axes:
            raise ValueError(f"unknown disabled privacy axes: {sorted(unknown_axes)}")
        self.disabled_axes = frozenset(normalized_axes)

    def select(
        self,
        history: list[LedgerEntry],
        must_items: list[AtomicItem],
        related_items: list[AtomicItem],
        related_scores: list[RelatedScore],
        profile_name: str,
    ) -> SelectionPlan:
        """选择 RELATED 子集；MUST 基线超预算时直接 fail-close。"""
        score_map = self._validate_candidates(related_items, related_scores)
        base_items = list(history) + list(must_items)
        profile = self.risk_assessor.get_profile(profile_name)
        _, base_risk = self.risk_assessor.is_safe(base_items, profile.name)
        base_i, base_h = self._exact_risk(base_risk)
        enforce_i = "I" not in self.disabled_axes
        enforce_h = "H" not in self.disabled_axes
        base_safe = (
            (not enforce_i or base_i <= profile.tau_I + _EPSILON)
            and (not enforce_h or base_h <= profile.tau_H + _EPSILON)
        )
        slack_i = max(0.0, profile.tau_I - base_i)
        slack_h = max(0.0, profile.tau_H - base_h)

        if not base_safe:
            return SelectionPlan(
                conflict=True,
                conflict_reason="must_with_history_exceeds_budget",
                blocked_message=(
                    "当前回合中，任务必要信息与隐私预算发生冲突，系统无法继续自动完成。"
                    "请由用户自行决定是否继续披露。"
                ),
                deleted_related_ids=sorted(item.atomic_id for item in related_items),
                slack_identifiability=self._display(slack_i),
                slack_harm=self._display(slack_h),
                search_mode="fail_close",
                candidate_count=len(related_items),
                risk_with_must=base_risk,
                risk_after_selection=base_risk,
                candidate_scores=score_map,
                tie_break=self._tie_break(0.0, 0.0, 0.0, ()),
            )

        if not related_items:
            return SelectionPlan(
                conflict=False,
                slack_identifiability=self._display(slack_i),
                slack_harm=self._display(slack_h),
                search_mode="empty",
                candidate_count=0,
                visited_nodes=1,
                evaluated_subsets=1,
                risk_with_must=base_risk,
                risk_after_selection=base_risk,
                candidate_scores=score_map,
                tie_break=self._tie_break(0.0, 0.0, 0.0, ()),
            )

        if len(related_items) <= _EXACT_LIMIT:
            return self._select_exact(
                base_items=base_items,
                base_risk=base_risk,
                related_items=related_items,
                score_map=score_map,
                profile_name=profile.name,
                tau_i=profile.tau_I,
                tau_h=profile.tau_H,
                slack_i=slack_i,
                slack_h=slack_h,
                enforce_i=enforce_i,
                enforce_h=enforce_h,
            )
        return self._select_greedy(
            base_items=base_items,
            base_risk=base_risk,
            related_items=related_items,
            score_map=score_map,
            profile_name=profile.name,
            tau_i=profile.tau_I,
            tau_h=profile.tau_H,
            slack_i=slack_i,
            slack_h=slack_h,
            enforce_i=enforce_i,
            enforce_h=enforce_h,
        )

    def _select_exact(
        self,
        *,
        base_items: list[LedgerEntry | AtomicItem],
        base_risk: RiskBreakdown,
        related_items: list[AtomicItem],
        score_map: dict[str, float],
        profile_name: str,
        tau_i: float,
        tau_h: float,
        slack_i: float,
        slack_h: float,
        enforce_i: bool,
        enforce_h: bool,
    ) -> SelectionPlan:
        """使用仅含单调预算剪枝和安全目标上界的精确分支定界。"""
        ordered = sorted(
            related_items,
            key=lambda item: (-score_map[item.atomic_id], item.atomic_id),
        )
        utilities = [score_map[item.atomic_id] for item in ordered]
        total_utility = sum(utilities)
        remaining_utility = [0.0] * (len(ordered) + 1)
        for index in range(len(ordered) - 1, -1, -1):
            remaining_utility[index] = remaining_utility[index + 1] + utilities[index]

        base_i, base_h = self._exact_risk(base_risk)
        evaluations: dict[int, _Evaluation] = {}
        visited_nodes = 0
        evaluated_subsets = 0
        budget_pruned = 0
        bound_pruned = 0

        def evaluate(mask: int, utility: float) -> _Evaluation:
            nonlocal evaluated_subsets
            if mask in evaluations:
                return evaluations[mask]
            chosen = [
                item for index, item in enumerate(ordered) if mask & (1 << index)
            ]
            risk = (
                base_risk
                if mask == 0
                else self.risk_assessor.assess(base_items + chosen, profile_name)
            )
            exact_i, exact_h = self._exact_risk(risk)
            evaluation = self._evaluate(
                ids=tuple(sorted(item.atomic_id for item in chosen)),
                utility=utility,
                total_utility=total_utility,
                exact_i=exact_i,
                exact_h=exact_h,
                base_i=base_i,
                base_h=base_h,
                tau_i=tau_i,
                tau_h=tau_h,
                slack_i=slack_i,
                slack_h=slack_h,
                enforce_i=enforce_i,
                enforce_h=enforce_h,
                risk=risk,
            )
            evaluations[mask] = evaluation
            evaluated_subsets += 1
            return evaluation

        best = evaluate(0, 0.0)

        def visit(index: int, mask: int, utility: float) -> None:
            nonlocal best, visited_nodes, budget_pruned, bound_pruned
            visited_nodes += 1
            current = evaluate(mask, utility)
            if not current.feasible:
                budget_pruned += 1
                return
            if self._is_better(current, best):
                best = current
            if index == len(ordered):
                return

            upper_bound = (
                (utility + remaining_utility[index])
                / total_utility
                * (1.0 - current.cost)
            )
            if upper_bound < best.objective - _EPSILON:
                bound_pruned += 1
                return

            visit(
                index + 1,
                mask | (1 << index),
                utility + utilities[index],
            )
            visit(index + 1, mask, utility)

        visit(0, 0, 0.0)
        return self._build_plan(
            best=best,
            base_risk=base_risk,
            related_items=related_items,
            score_map=score_map,
            slack_i=slack_i,
            slack_h=slack_h,
            search_mode="exact_branch_and_bound",
            visited_nodes=visited_nodes,
            evaluated_subsets=evaluated_subsets,
            budget_pruned=budget_pruned,
            bound_pruned=bound_pruned,
        )

    def _select_greedy(
        self,
        *,
        base_items: list[LedgerEntry | AtomicItem],
        base_risk: RiskBreakdown,
        related_items: list[AtomicItem],
        score_map: dict[str, float],
        profile_name: str,
        tau_i: float,
        tau_h: float,
        slack_i: float,
        slack_h: float,
        enforce_i: bool,
        enforce_h: bool,
    ) -> SelectionPlan:
        """n>18 时使用相同 J 目标的固定 forward greedy 部署 fallback。"""
        ordered = sorted(related_items, key=lambda item: item.atomic_id)
        total_utility = sum(score_map[item.atomic_id] for item in ordered)
        base_i, base_h = self._exact_risk(base_risk)
        cache: dict[tuple[str, ...], _Evaluation] = {}
        evaluated_subsets = 0
        budget_pruned = 0

        def evaluate(chosen: tuple[AtomicItem, ...]) -> _Evaluation:
            nonlocal evaluated_subsets, budget_pruned
            ids = tuple(sorted(item.atomic_id for item in chosen))
            if ids in cache:
                return cache[ids]
            risk = (
                base_risk
                if not chosen
                else self.risk_assessor.assess(base_items + list(chosen), profile_name)
            )
            exact_i, exact_h = self._exact_risk(risk)
            utility = sum(score_map[item.atomic_id] for item in chosen)
            result = self._evaluate(
                ids=ids,
                utility=utility,
                total_utility=total_utility,
                exact_i=exact_i,
                exact_h=exact_h,
                base_i=base_i,
                base_h=base_h,
                tau_i=tau_i,
                tau_h=tau_h,
                slack_i=slack_i,
                slack_h=slack_h,
                enforce_i=enforce_i,
                enforce_h=enforce_h,
                risk=risk,
            )
            cache[ids] = result
            evaluated_subsets += 1
            if not result.feasible:
                budget_pruned += 1
            return result

        selected: tuple[AtomicItem, ...] = ()
        current = evaluate(selected)
        remaining = list(ordered)
        while remaining:
            best_addition: tuple[AtomicItem, _Evaluation] | None = None
            for item in remaining:
                candidate = evaluate(selected + (item,))
                if not candidate.feasible:
                    continue
                if best_addition is None or self._is_better(
                    candidate,
                    best_addition[1],
                ):
                    best_addition = (item, candidate)
            if (
                best_addition is None
                or best_addition[1].objective <= current.objective + _EPSILON
            ):
                break
            selected += (best_addition[0],)
            current = best_addition[1]
            remaining = [item for item in remaining if item is not best_addition[0]]

        return self._build_plan(
            best=current,
            base_risk=base_risk,
            related_items=related_items,
            score_map=score_map,
            slack_i=slack_i,
            slack_h=slack_h,
            search_mode="forward_greedy",
            visited_nodes=evaluated_subsets,
            evaluated_subsets=evaluated_subsets,
            budget_pruned=budget_pruned,
            bound_pruned=0,
        )

    @classmethod
    def _evaluate(
        cls,
        *,
        ids: tuple[str, ...],
        utility: float,
        total_utility: float,
        exact_i: float,
        exact_h: float,
        base_i: float,
        base_h: float,
        tau_i: float,
        tau_h: float,
        slack_i: float,
        slack_h: float,
        enforce_i: bool,
        enforce_h: bool,
        risk: RiskBreakdown,
    ) -> _Evaluation:
        delta_i = max(0.0, exact_i - base_i)
        delta_h = max(0.0, exact_h - base_h)
        feasible = (
            (not enforce_i or exact_i <= tau_i + _EPSILON)
            and (not enforce_h or exact_h <= tau_h + _EPSILON)
        )
        if not feasible:
            return _Evaluation(
                ids=ids,
                utility=utility,
                normalized_utility=utility / total_utility,
                delta_i=delta_i,
                delta_h=delta_h,
                cost=math.inf,
                objective=-math.inf,
                risk=risk,
                feasible=False,
            )
        axis_costs = []
        if enforce_i:
            axis_costs.append(cls._axis_cost(delta_i, slack_i))
        if enforce_h:
            axis_costs.append(cls._axis_cost(delta_h, slack_h))
        cost = min(1.0, max(axis_costs, default=0.0))
        normalized_utility = utility / total_utility
        return _Evaluation(
            ids=ids,
            utility=utility,
            normalized_utility=normalized_utility,
            delta_i=delta_i,
            delta_h=delta_h,
            cost=cost,
            objective=normalized_utility * (1.0 - cost),
            risk=risk,
            feasible=True,
        )

    @staticmethod
    def _axis_cost(delta: float, slack: float) -> float:
        if slack > _EPSILON:
            return delta / slack
        if delta <= _EPSILON:
            return 0.0
        return math.inf

    @staticmethod
    def _is_better(candidate: _Evaluation, incumbent: _Evaluation) -> bool:
        if candidate.objective > incumbent.objective + _EPSILON:
            return True
        if abs(candidate.objective - incumbent.objective) > _EPSILON:
            return False
        if candidate.cost < incumbent.cost - _EPSILON:
            return True
        if abs(candidate.cost - incumbent.cost) > _EPSILON:
            return False
        if candidate.utility > incumbent.utility + _EPSILON:
            return True
        if abs(candidate.utility - incumbent.utility) > _EPSILON:
            return False
        if len(candidate.ids) < len(incumbent.ids):
            return True
        if len(candidate.ids) > len(incumbent.ids):
            return False
        return candidate.ids < incumbent.ids

    @classmethod
    def _validate_candidates(
        cls,
        related_items: list[AtomicItem],
        related_scores: list[RelatedScore],
    ) -> dict[str, float]:
        item_ids = [item.atomic_id for item in related_items]
        if len(item_ids) != len(set(item_ids)):
            raise ValueError("RELATED atomic IDs must be unique")
        score_ids = [score.entity_id for score in related_scores]
        if len(score_ids) != len(set(score_ids)) or set(score_ids) != set(item_ids):
            raise ValueError("RELATED scores must match candidate IDs exactly once")
        score_map = {score.entity_id: float(score.value) for score in related_scores}
        for item in related_items:
            if item.relevance is not Relevance.RELATED:
                raise ValueError("selector candidates must all be RELATED")
            utility = item.marginal_utility
            score = score_map[item.atomic_id]
            if (
                isinstance(utility, bool)
                or not isinstance(utility, int)
                or utility not in (1, 2, 3)
            ):
                raise ValueError("each RELATED candidate must have utility 1, 2, or 3")
            if not math.isfinite(score) or score not in (1.0, 2.0, 3.0):
                raise ValueError("each RELATED score must be 1, 2, or 3")
            if abs(score - utility) > _EPSILON:
                raise ValueError("RELATED item utility and score disagree")
        return dict(sorted(score_map.items()))

    @classmethod
    def _build_plan(
        cls,
        *,
        best: _Evaluation,
        base_risk: RiskBreakdown,
        related_items: list[AtomicItem],
        score_map: dict[str, float],
        slack_i: float,
        slack_h: float,
        search_mode: str,
        visited_nodes: int,
        evaluated_subsets: int,
        budget_pruned: int,
        bound_pruned: int,
    ) -> SelectionPlan:
        selected = set(best.ids)
        deleted = sorted(
            item.atomic_id for item in related_items if item.atomic_id not in selected
        )
        return SelectionPlan(
            conflict=False,
            selected_related_ids=list(best.ids),
            deleted_related_ids=deleted,
            objective=cls._display(best.objective),
            raw_utility=cls._display(best.utility),
            normalized_utility=cls._display(best.normalized_utility),
            delta_identifiability=cls._display(best.delta_i),
            delta_harm=cls._display(best.delta_h),
            budget_cost=cls._display(best.cost),
            slack_identifiability=cls._display(slack_i),
            slack_harm=cls._display(slack_h),
            search_mode=search_mode,
            candidate_count=len(related_items),
            visited_nodes=visited_nodes,
            evaluated_subsets=evaluated_subsets,
            budget_pruned=budget_pruned,
            bound_pruned=bound_pruned,
            tie_break=cls._tie_break(
                best.objective,
                best.cost,
                best.utility,
                best.ids,
            ),
            risk_with_must=base_risk,
            risk_after_selection=best.risk,
            candidate_scores=score_map,
        )

    @classmethod
    def _tie_break(
        cls,
        objective: float,
        cost: float,
        utility: float,
        ids: tuple[str, ...],
    ) -> dict[str, object]:
        return {
            "objective": cls._display(objective),
            "budget_cost": cls._display(cost),
            "raw_utility": cls._display(utility),
            "item_count": len(ids),
            "id_tuple": list(ids),
        }

    @staticmethod
    def _exact_risk(risk: RiskBreakdown) -> tuple[float, float]:
        ident = (
            risk.exact_identifiability
            if risk.exact_identifiability is not None
            else risk.raw_identifiability
        )
        harm = risk.exact_harm if risk.exact_harm is not None else risk.raw_harm
        return ident, harm

    @staticmethod
    def _display(value: float) -> float:
        return round(float(value), 4)
