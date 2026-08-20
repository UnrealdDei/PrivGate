"""将 Call B 的 RELATED 等级转为确定性 utility 分数。"""

from __future__ import annotations

from ..models import AtomicItem, RelatedScore, Relevance


class RelatedUtilityScorer:
    """不再调用 SLM，直接采用 Call B 给出的 1--3 级边际效用。"""

    def score(
        self,
        related_items: list[AtomicItem],
    ) -> list[RelatedScore]:
        """返回与 Call B 等级一一对应的确定性分数。"""
        scores: list[RelatedScore] = []
        for item in related_items:
            value = item.marginal_utility
            if item.relevance is not Relevance.RELATED:
                raise ValueError("RelatedUtilityScorer 只能接收 RELATED 项。")
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 3:
                raise ValueError("RELATED 项必须带有 1--3 的整数边际效用。")
            scores.append(
                RelatedScore(
                    entity_id=item.atomic_id,
                    value=float(value),
                    breakdown={"marginal_utility": float(value)},
                )
            )
        return scores
