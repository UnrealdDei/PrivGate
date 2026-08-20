"""Call B：条件原子化、三分类与 RELATED 边际效用。"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from typing import Any

from ..clients import LLMClient
from ..models import (
    AtomicAssessment,
    AtomicItem,
    EntityCategory,
    LLMCallTrace,
    PrivacyEntity,
    Relevance,
    SimplifiedTaskCard,
)
from ..prompts import build_relevance_utility_prompt
from ..taxonomy import (
    category_for_subtype,
    family_for_subtype,
    normalize_relevance,
    normalize_subtype,
)
from ..utils.json_utils import parse_llm_json, run_validated_stage


class UtilitySlotAssessor:
    """用一次本地 SLM 调用完成原子化、三分类和效用分级。"""

    PROMPT_VERSION = "relevance_utility_v2"

    def __init__(self, client: LLMClient):
        self.client = client

    def assess(
        self,
        text: str,
        taskcard: SimplifiedTaskCard,
        entities: list[PrivacyEntity],
    ) -> AtomicAssessment:
        """返回 Call B 原子项及调用记录。"""
        if not entities:
            return AtomicAssessment(
                items=[],
                trace=LLMCallTrace(
                    stage="call_b",
                    prompt_version=self.PROMPT_VERSION,
                    attempts=0,
                ),
            )

        prompt = build_relevance_utility_prompt(text, taskcard, entities)
        items, trace = run_validated_stage(
            self.client,
            prompt,
            stage="call_b",
            prompt_version=self.PROMPT_VERSION,
            validator=lambda raw: self._parse_items(entities, raw),
            max_attempts=3,
        )
        return AtomicAssessment(items=items, trace=trace)

    def _parse_items(
        self,
        entities: list[PrivacyEntity],
        raw_output: str,
    ) -> list[AtomicItem]:
        """解析并校验一次 Call B 原始输出。"""
        payload = parse_llm_json(raw_output)
        if isinstance(payload, dict):
            raw_items = payload.get("atomic_items")
        elif isinstance(payload, list) and '"atomic_items"' in raw_output:
            raw_items = payload
        else:
            raw_items = None
        if not isinstance(raw_items, list):
            raise ValueError("Call B 输出必须包含 atomic_items 数组。")

        source_by_id: dict[str, PrivacyEntity] = {entity.entity_id: entity for entity in entities}
        expanded_items: list[Any] = []
        for item in raw_items:
            if isinstance(item, dict):
                source_ids = item.get("source_entity_ids")
                atomic_text = item.get("text")
                if (
                    isinstance(source_ids, list)
                    and len(source_ids) > 1
                    and isinstance(atomic_text, str)
                    and all(source_id in source_by_id for source_id in source_ids)
                    and not any(
                        atomic_text in source_by_id[source_id].text
                        for source_id in source_ids
                    )
                    and all(source_by_id[source_id].text in atomic_text for source_id in source_ids)
                ):
                    for source_id in source_ids:
                        split_item = dict(item)
                        split_item["source_entity_ids"] = [source_id]
                        split_item["text"] = source_by_id[source_id].text
                        expanded_items.append(split_item)
                    continue
            expanded_items.append(item)

        normalized_items: list[dict[str, Any]] = []
        fact_indexes: dict[tuple[str, str, str], int] = {}
        covered_source_ids: set[str] = set()

        for item in expanded_items:
            if not isinstance(item, dict):
                raise ValueError("Call B 原子项必须是 JSON 对象。")
            raw_source_ids = item.get("source_entity_ids")
            if (
                not isinstance(raw_source_ids, list)
                or not raw_source_ids
                or any(not isinstance(value, str) or not value for value in raw_source_ids)
            ):
                raise ValueError("Call B 原子项缺少有效的 source_entity_ids。")
            source_entity_ids = sorted(set(raw_source_ids))
            if any(source_id not in source_by_id for source_id in source_entity_ids):
                raise ValueError("Call B 原子项包含未知的 source_entity_ids。")

            atomic_text = item.get("text")
            if not isinstance(atomic_text, str) or not atomic_text.strip():
                raise ValueError("Call B 原子项文本不能为空。")
            if not any(
                atomic_text in source_by_id[source_id].text for source_id in source_entity_ids
            ):
                raise ValueError("Call B 原子项文本必须逐字来自所引用的实体。")

            subtype = normalize_subtype(str(item.get("type") or item.get("subtype") or "其他"))
            relevance = Relevance(normalize_relevance(str(item.get("relevance") or "irrelevant")))
            marginal_utility = item.get("marginal_utility")
            if (
                relevance is Relevance.RELATED
                and isinstance(marginal_utility, str)
                and marginal_utility in {"1", "2", "3"}
            ):
                marginal_utility = int(marginal_utility)
            self._validate_utility(relevance, marginal_utility)
            covered_source_ids.update(source_entity_ids)

            family = family_for_subtype(subtype)
            fact_key = (family, subtype, self._normalize_fact_text(atomic_text))
            if fact_key in fact_indexes:
                existing = normalized_items[fact_indexes[fact_key]]
                if (
                    existing["relevance"] != relevance
                    or existing["marginal_utility"] != marginal_utility
                ):
                    raise ValueError("Call B 对同一原子事实给出了冲突标签或效用。")
                existing["source_entity_ids"] = sorted(
                    set(existing["source_entity_ids"]) | set(source_entity_ids)
                )
                representative_key = (source_entity_ids[0], atomic_text)
                if representative_key < existing["representative_key"]:
                    existing["text"] = atomic_text
                    existing["representative_key"] = representative_key
                continue

            fact_indexes[fact_key] = len(normalized_items)
            normalized_items.append(
                {
                    "source_entity_ids": source_entity_ids,
                    "text": atomic_text,
                    "subtype": subtype,
                    "family": family,
                    "fact_key": fact_key,
                    "representative_key": (source_entity_ids[0], atomic_text),
                    "relevance": relevance,
                    "marginal_utility": marginal_utility,
                }
            )

        missing_source_ids = set(source_by_id) - covered_source_ids
        if missing_source_ids:
            missing = ", ".join(sorted(missing_source_ids))
            raise ValueError(f"Call B 未覆盖 Call A 实体：{missing}")

        normalized_items.sort(
            key=lambda item: (
                item["source_entity_ids"][0],
                item["fact_key"],
                item["representative_key"],
            )
        )
        primary_ids = [item["source_entity_ids"][0] for item in normalized_items]
        item_counts = Counter(primary_ids)
        item_indexes: defaultdict[str, int] = defaultdict(int)
        items: list[AtomicItem] = []
        for item in normalized_items:
            source_entity_ids = item["source_entity_ids"]
            primary_id = source_entity_ids[0]
            item_indexes[primary_id] += 1
            atomic_id = (
                primary_id
                if item_counts[primary_id] == 1
                else f"{primary_id}-{item_indexes[primary_id]}"
            )
            subtype = item["subtype"]
            category_text = category_for_subtype(subtype)
            items.append(
                AtomicItem(
                    atomic_id=str(atomic_id),
                    source_entity_ids=source_entity_ids,
                    text=item["text"],
                    category=EntityCategory(category_text),
                    subtype=subtype,
                    family=item["family"],
                    relevance=item["relevance"],
                    marginal_utility=item["marginal_utility"],
                    notes="由 Call B 原子化与任务内作用判断得到",
                )
            )
        return items

    @staticmethod
    def _validate_utility(relevance: Relevance, value: object) -> None:
        if relevance is Relevance.RELATED:
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 3:
                raise ValueError("Call B 的 RELATED 项必须有 1--3 的整数边际效用。")
        elif value is not None:
            raise ValueError("Call B 的 MUST/IRRELEVANT 项边际效用必须为 null。")

    @staticmethod
    def _normalize_fact_text(value: str) -> str:
        normalized = unicodedata.normalize("NFKC", value).casefold()
        return re.sub(r"\s+", " ", normalized).strip()
