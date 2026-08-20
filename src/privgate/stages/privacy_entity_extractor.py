"""Call A 联合结果中的隐私实体确定性适配器。"""

from __future__ import annotations

from ..models import PrivacyEntity, TaskEntityAnalysis


class PrivacyEntityExtractor:
    """读取已由 Call A 解析并验证的隐私实体，不再调用 SLM。"""

    def extract(self, analysis: TaskEntityAnalysis) -> list[PrivacyEntity]:
        """返回副本，避免下游原地修改 Call A 审计结果。"""
        return [entity.model_copy(deep=True) for entity in analysis.entities]
