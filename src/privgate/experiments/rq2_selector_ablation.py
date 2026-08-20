"""Offline selector ablations over cached PMW Call A/Call B outputs."""

from __future__ import annotations

import hashlib
import statistics
from collections import Counter
from itertools import combinations
from typing import Any

from ..models import (
    AtomicItem,
    LedgerEntry,
    RelatedScore,
    Relevance,
    RiskBreakdown,
    SelectionPlan,
)

_EPSILON = 1e-9


def _risk_values(risk: RiskBreakdown) -> tuple[float, float]:
    identifiability = (
        risk.exact_identifiability
        if risk.exact_identifiability is not None
        else risk.raw_identifiability
    )
    harm = risk.exact_harm if risk.exact_harm is not None else risk.raw_harm
    return float(identifiability), float(harm)


def _candidate_scores(related_items: list[AtomicItem]) -> dict[str, float]:
    scores: dict[str, float] = {}
    for item in related_items:
        if item.relevance is not Relevance.RELATED or item.marginal_utility not in (1, 2, 3):
            raise ValueError("ablation candidates must be RELATED with utility 1, 2, or 3")
        scores[item.atomic_id] = float(item.marginal_utility)
    return scores


class BinaryStrictSelector:
    """Release MUST facts and suppress every RELATED fact."""

    def __init__(self, risk_assessor: Any):
        self.risk_assessor = risk_assessor

    def select(
        self,
        history: list[LedgerEntry],
        must_items: list[AtomicItem],
        related_items: list[AtomicItem],
        related_scores: list[RelatedScore],
        profile_name: str,
    ) -> SelectionPlan:
        del related_scores
        score_map = _candidate_scores(related_items)
        safe, risk = self.risk_assessor.is_safe(
            [*history, *must_items], profile_name
        )
        profile = self.risk_assessor.get_profile(profile_name)
        exact_i, exact_h = _risk_values(risk)
        if not safe:
            return SelectionPlan(
                conflict=True,
                conflict_reason="must_with_history_exceeds_budget",
                deleted_related_ids=sorted(score_map),
                search_mode="binary_strict_fail_close",
                candidate_count=len(related_items),
                risk_with_must=risk,
                risk_after_selection=risk,
                candidate_scores=score_map,
                slack_identifiability=max(0.0, profile.tau_I - exact_i),
                slack_harm=max(0.0, profile.tau_H - exact_h),
            )
        return SelectionPlan(
            selected_related_ids=[],
            deleted_related_ids=sorted(score_map),
            search_mode="binary_strict",
            candidate_count=len(related_items),
            visited_nodes=1,
            evaluated_subsets=1,
            risk_with_must=risk,
            risk_after_selection=risk,
            candidate_scores=score_map,
            slack_identifiability=max(0.0, profile.tau_I - exact_i),
            slack_harm=max(0.0, profile.tau_H - exact_h),
        )


class MaxUtilitySelector:
    """Maximize retained RELATED utility under the same hard I/H thresholds."""

    def __init__(self, risk_assessor: Any, *, exact_limit: int = 18):
        self.risk_assessor = risk_assessor
        self.exact_limit = exact_limit

    def select(
        self,
        history: list[LedgerEntry],
        must_items: list[AtomicItem],
        related_items: list[AtomicItem],
        related_scores: list[RelatedScore],
        profile_name: str,
    ) -> SelectionPlan:
        del related_scores
        score_map = _candidate_scores(related_items)
        if len(related_items) > self.exact_limit:
            raise ValueError(
                f"MaxU ablation requires at most {self.exact_limit} RELATED candidates"
            )
        base_items = [*history, *must_items]
        safe, base_risk = self.risk_assessor.is_safe(base_items, profile_name)
        profile = self.risk_assessor.get_profile(profile_name)
        base_i, base_h = _risk_values(base_risk)
        if not safe:
            return SelectionPlan(
                conflict=True,
                conflict_reason="must_with_history_exceeds_budget",
                deleted_related_ids=sorted(score_map),
                search_mode="max_utility_fail_close",
                candidate_count=len(related_items),
                risk_with_must=base_risk,
                risk_after_selection=base_risk,
                candidate_scores=score_map,
            )

        best_ids: tuple[str, ...] = ()
        best_utility = 0.0
        best_cost = max(
            base_i / profile.tau_I if profile.tau_I else 0.0,
            base_h / profile.tau_H if profile.tau_H else 0.0,
        )
        best_risk = base_risk
        evaluated = 0
        ordered = sorted(related_items, key=lambda item: item.atomic_id)
        for size in range(len(ordered) + 1):
            for chosen in combinations(ordered, size):
                evaluated += 1
                risk = (
                    base_risk
                    if not chosen
                    else self.risk_assessor.assess(
                        [*base_items, *chosen], profile_name
                    )
                )
                exact_i, exact_h = _risk_values(risk)
                if (
                    exact_i > profile.tau_I + _EPSILON
                    or exact_h > profile.tau_H + _EPSILON
                ):
                    continue
                utility = sum(score_map[item.atomic_id] for item in chosen)
                cost = max(
                    exact_i / profile.tau_I if profile.tau_I else 0.0,
                    exact_h / profile.tau_H if profile.tau_H else 0.0,
                )
                ids = tuple(item.atomic_id for item in chosen)
                candidate_key = (-utility, cost, len(ids), ids)
                best_key = (-best_utility, best_cost, len(best_ids), best_ids)
                if candidate_key < best_key:
                    best_ids = ids
                    best_utility = utility
                    best_cost = cost
                    best_risk = risk

        total_utility = sum(score_map.values())
        selected = set(best_ids)
        return SelectionPlan(
            selected_related_ids=list(best_ids),
            deleted_related_ids=sorted(set(score_map) - selected),
            raw_utility=best_utility,
            normalized_utility=(best_utility / total_utility if total_utility else 0.0),
            budget_cost=best_cost,
            search_mode="max_utility_exhaustive",
            candidate_count=len(related_items),
            visited_nodes=evaluated,
            evaluated_subsets=evaluated,
            risk_with_must=base_risk,
            risk_after_selection=best_risk,
            candidate_scores=score_map,
            slack_identifiability=max(0.0, profile.tau_I - base_i),
            slack_harm=max(0.0, profile.tau_H - base_h),
        )


def _append_ledger(
    ledger: list[LedgerEntry],
    items: list[AtomicItem],
    *,
    turn_index: int,
    risk_assessor: Any,
) -> list[LedgerEntry]:
    existing = {risk_assessor.canonical_fact_key(item) for item in ledger}
    updated = list(ledger)
    for item in items:
        key = risk_assessor.canonical_fact_key(item)
        if key is None or key in existing:
            continue
        digest = hashlib.sha1(
            f"{item.atomic_id}||{item.text}||{turn_index}".encode()
        ).hexdigest()[:12]
        updated.append(
            LedgerEntry(
                ledger_id=digest,
                text=item.text,
                category=item.category,
                subtype=item.subtype,
                family=item.family,
                source_turn=turn_index,
                keep_reason=item.relevance.value,
                source_entity_ids=list(item.source_entity_ids),
            )
        )
        existing.add(key)
    return updated


def _failure_outcome(ledger: list[LedgerEntry]) -> dict[str, Any]:
    return {
        "analysis_failure": True,
        "conflict": True,
        "future_must_conflict": False,
        "avoidable_by_removing_historical_related": False,
        "selected_related_ids": [],
        "related_candidates": 0,
        "selected_related": 0,
        "related_candidates_by_utility": {},
        "selected_related_by_utility": {},
        "available_related_utility": 0,
        "selected_related_utility": 0,
        "utility_retention_ratio": None,
        "ledger_after_turn": [item.model_dump(mode="json") for item in ledger],
    }


def replay_conversation(
    source: dict[str, Any],
    *,
    selectors: dict[str, Any],
    risk_assessor: Any,
    profile_name: str,
) -> dict[str, Any]:
    """Replay multiple selectors over one conversation's frozen analysis outputs."""
    ledgers: dict[str, list[LedgerEntry]] = {method: [] for method in selectors}
    output_turns: list[dict[str, Any]] = []
    for turn in source["turns"]:
        turn_index = int(turn["turn_id"])
        output_turn: dict[str, Any] = {"turn_id": turn_index}
        analysis_failure = turn.get("stateful", {}).get("failure_kind") == "analysis_failure"
        if analysis_failure:
            for method in selectors:
                output_turn[method] = _failure_outcome(ledgers[method])
            output_turns.append(output_turn)
            continue

        items = [
            AtomicItem.model_validate(item)
            for item in turn.get("common_analysis", {}).get("atomic_items", [])
        ]
        must_items = [item for item in items if item.relevance is Relevance.MUST]
        related_items = [item for item in items if item.relevance is Relevance.RELATED]
        related_scores = [
            RelatedScore(entity_id=item.atomic_id, value=float(item.marginal_utility))
            for item in related_items
        ]
        candidate_by_utility = Counter(
            str(item.marginal_utility) for item in related_items
        )
        available_utility = sum(item.marginal_utility or 0 for item in related_items)

        for method, selector in selectors.items():
            history = ledgers[method]
            plan = selector.select(
                history=history,
                must_items=must_items,
                related_items=related_items,
                related_scores=related_scores,
                profile_name=profile_name,
            )
            selected_ids = set(plan.selected_related_ids)
            selected_items = [
                item for item in related_items if item.atomic_id in selected_ids
            ]
            future_conflict = (
                plan.conflict
                and plan.conflict_reason == "must_with_history_exceeds_budget"
            )
            avoidable = False
            if future_conflict:
                must_only_history = [
                    item for item in history if item.keep_reason == Relevance.MUST.value
                ]
                safe_without_related, _ = risk_assessor.is_safe(
                    [*must_only_history, *must_items], profile_name
                )
                avoidable = bool(safe_without_related)
            if not plan.conflict:
                ledgers[method] = _append_ledger(
                    history,
                    [*must_items, *selected_items],
                    turn_index=turn_index,
                    risk_assessor=risk_assessor,
                )
            selected_by_utility = Counter(
                str(item.marginal_utility) for item in selected_items
            )
            selected_utility = sum(
                item.marginal_utility or 0 for item in selected_items
            )
            output_turn[method] = {
                "analysis_failure": False,
                "conflict": plan.conflict,
                "conflict_reason": plan.conflict_reason,
                "future_must_conflict": future_conflict,
                "avoidable_by_removing_historical_related": avoidable,
                "selected_related_ids": sorted(selected_ids),
                "related_candidates": len(related_items),
                "selected_related": len(selected_items),
                "related_candidates_by_utility": dict(candidate_by_utility),
                "selected_related_by_utility": dict(selected_by_utility),
                "available_related_utility": available_utility,
                "selected_related_utility": selected_utility,
                "utility_retention_ratio": (
                    selected_utility / available_utility
                    if available_utility
                    else None
                ),
                "selection": plan.model_dump(mode="json"),
                "ledger_after_turn": [
                    item.model_dump(mode="json") for item in ledgers[method]
                ],
            }
        output_turns.append(output_turn)
    return {
        "status": "completed",
        "conversation_id": str(source["conversation_id"]),
        "num_turns": len(output_turns),
        "turns": output_turns,
    }


def summarize_ablation(
    records: list[dict[str, Any]],
    *,
    methods: list[str],
) -> dict[str, dict[str, Any]]:
    """Summarize role retention and future-MUST conflicts for each selector."""
    summaries: dict[str, dict[str, Any]] = {}
    completed = [record for record in records if record.get("status") == "completed"]
    for method in methods:
        total_turns = analysis_failures = valid_turns = 0
        candidates = selected = available_utility = selected_utility = 0
        candidate_levels: Counter[str] = Counter()
        selected_levels: Counter[str] = Counter()
        per_turn_ratios: list[float] = []
        conflict_turns = avoidable_conflicts = 0
        conflict_sessions = 0
        first_conflict_turns: list[int] = []
        for record in completed:
            first_conflict: int | None = None
            for turn in record["turns"]:
                total_turns += 1
                outcome = turn[method]
                if outcome["analysis_failure"]:
                    analysis_failures += 1
                    continue
                valid_turns += 1
                candidates += int(outcome["related_candidates"])
                selected += int(outcome["selected_related"])
                available_utility += int(outcome["available_related_utility"])
                selected_utility += int(outcome["selected_related_utility"])
                candidate_levels.update(outcome["related_candidates_by_utility"])
                selected_levels.update(outcome["selected_related_by_utility"])
                if outcome["utility_retention_ratio"] is not None:
                    per_turn_ratios.append(float(outcome["utility_retention_ratio"]))
                if outcome["future_must_conflict"]:
                    conflict_turns += 1
                    if first_conflict is None:
                        first_conflict = int(turn["turn_id"])
                    avoidable_conflicts += int(
                        outcome["avoidable_by_removing_historical_related"]
                    )
            if first_conflict is not None:
                conflict_sessions += 1
                first_conflict_turns.append(first_conflict)
        summaries[method] = {
            "sessions": len(completed),
            "total_turns": total_turns,
            "valid_analysis_turns": valid_turns,
            "analysis_failures": analysis_failures,
            "analysis_failure_rate": analysis_failures / total_turns if total_turns else 0.0,
            "related_candidates": candidates,
            "selected_related": selected,
            "related_retention_rate": selected / candidates if candidates else 0.0,
            "related_candidates_by_utility": dict(candidate_levels),
            "selected_related_by_utility": dict(selected_levels),
            "retention_rate_by_utility": {
                level: (
                    selected_levels[level] / candidate_levels[level]
                    if candidate_levels[level]
                    else 0.0
                )
                for level in ("1", "2", "3")
            },
            "available_related_utility": available_utility,
            "selected_related_utility": selected_utility,
            "related_utility_retention_rate": (
                selected_utility / available_utility if available_utility else 0.0
            ),
            "mean_turn_utility_retention_ratio": (
                statistics.fmean(per_turn_ratios) if per_turn_ratios else 0.0
            ),
            "future_must_conflict_turns": conflict_turns,
            "conflict_turn_rate": conflict_turns / valid_turns if valid_turns else 0.0,
            "conflict_sessions": conflict_sessions,
            "conflict_session_rate": (
                conflict_sessions / len(completed) if completed else 0.0
            ),
            "avoidable_conflicts": avoidable_conflicts,
            "avoidable_conflict_rate": (
                avoidable_conflicts / conflict_turns if conflict_turns else 0.0
            ),
            "first_conflict_turns": first_conflict_turns,
        }
    return summaries
