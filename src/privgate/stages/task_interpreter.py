"""Call A：TaskCard 与完整隐私实体联合提取。"""

from __future__ import annotations

import re

from ..clients import LLMClient
from ..models import (
    EntityCategory,
    PrivacyEntity,
    SimplifiedTaskCard,
    TaskEntityAnalysis,
)
from ..prompts import build_task_entity_prompt
from ..taxonomy import category_for_subtype, normalize_subtype
from ..utils.json_utils import parse_llm_json, run_validated_stage

_EMAIL_PATTERN = re.compile(
    r"(?<![\w@])[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@"
    r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)+(?![\w@])"
)
_PHONE_PATTERN = re.compile(r"(?<![\w@])\+?\d[\d(). -]{7,}\d(?![\w@])")


class TaskInterpreter:
    """用一次本地 SLM 调用生成 TaskCard 和完整隐私实体。"""

    PROMPT_VERSION = "task_entity_v2"

    def __init__(self, client: LLMClient):
        self.client = client

    def extract(self, text: str) -> TaskEntityAnalysis:
        """调用一次 LLM，并严格解析联合 Call A 输出。"""
        prompt = build_task_entity_prompt(text)
        parsed, trace = run_validated_stage(
            self.client,
            prompt,
            stage="call_a",
            prompt_version=self.PROMPT_VERSION,
            validator=lambda raw: self._parse_output(text, raw),
        )
        taskcard, entities = parsed
        return TaskEntityAnalysis(taskcard=taskcard, entities=entities, trace=trace)

    def _parse_output(
        self,
        text: str,
        raw_output: str,
    ) -> tuple[SimplifiedTaskCard, list[PrivacyEntity]]:
        """解析并校验一次 Call A 原始输出。"""
        payload = parse_llm_json(raw_output)
        if not isinstance(payload, dict):
            raise ValueError("Call A 输出必须是 JSON 对象。")

        taskcard_payload = payload.get("taskcard")
        entity_payload = payload.get("privacy_entities")
        if not isinstance(taskcard_payload, dict):
            raise ValueError("Call A 缺少 taskcard 对象。")
        if not isinstance(entity_payload, list):
            raise ValueError("Call A 缺少 privacy_entities 数组。")

        taskcard = SimplifiedTaskCard.from_llm_payload(taskcard_payload)
        entities = self._parse_entities(text, entity_payload)
        return taskcard, entities

    @staticmethod
    def _parse_entities(text: str, payload: list[object]) -> list[PrivacyEntity]:
        entities: list[PrivacyEntity] = []
        seen: set[tuple[str, str]] = set()
        for index, item in enumerate(payload, start=1):
            if not isinstance(item, dict):
                raise ValueError(f"Call A 第 {index} 个隐私实体不是 JSON 对象。")
            entity_text = str(item.get("text") or item.get("entity") or "")
            if not entity_text:
                raise ValueError(f"Call A 第 {index} 个隐私实体文本为空。")
            start_char, end_char = TaskInterpreter._resolve_source_span(text, entity_text)
            entity_text = text[start_char:end_char]

            subtype = normalize_subtype(str(item.get("subtype") or item.get("type") or "其他"))
            category = EntityCategory(category_for_subtype(subtype))
            fact_key = (entity_text, subtype)
            if fact_key in seen:
                continue
            seen.add(fact_key)
            entities.append(
                PrivacyEntity(
                    entity_id=f"e{len(entities) + 1}",
                    text=entity_text,
                    category=category,
                    subtype=subtype,
                    start_char=start_char,
                    end_char=end_char,
                )
            )
        entities = [
            entity
            for entity in entities
            if not any(
                other is not entity
                and other.subtype == entity.subtype
                and other.start_char <= entity.start_char
                and entity.end_char <= other.end_char
                and (
                    other.start_char < entity.start_char
                    or entity.end_char < other.end_char
                )
                for other in entities
            )
        ]
        TaskInterpreter._append_structured_identifiers(text, entities)
        return entities

    @staticmethod
    def _resolve_source_span(text: str, entity_text: str) -> tuple[int, int]:
        start_char = text.find(entity_text)
        if start_char >= 0:
            return start_char, start_char + len(entity_text)

        matches = list(re.finditer(re.escape(entity_text), text, flags=re.IGNORECASE))
        if len(matches) == 1:
            return matches[0].span()

        compact_text, source_positions = TaskInterpreter._compact_non_whitespace(text)
        compact_entity, _ = TaskInterpreter._compact_non_whitespace(entity_text)
        compact_start = compact_text.find(compact_entity)
        if (
            compact_entity
            and compact_start >= 0
            and compact_text.find(compact_entity, compact_start + 1) < 0
        ):
            compact_end = compact_start + len(compact_entity)
            return source_positions[compact_start], source_positions[compact_end - 1] + 1
        raise ValueError(f"Call A 隐私实体不在原文中：{entity_text}")

    @staticmethod
    def _compact_non_whitespace(value: str) -> tuple[str, list[int]]:
        compact: list[str] = []
        source_positions: list[int] = []
        for source_index, character in enumerate(value):
            if character.isspace():
                continue
            folded = character.casefold()
            compact.extend(folded)
            source_positions.extend([source_index] * len(folded))
        return "".join(compact), source_positions

    @staticmethod
    def _append_structured_identifiers(
        text: str,
        entities: list[PrivacyEntity],
    ) -> None:
        matches: list[tuple[int, int, str]] = []
        matches.extend((*match.span(), "邮箱") for match in _EMAIL_PATTERN.finditer(text))
        matches.extend(
            (*match.span(), "电话号码")
            for match in _PHONE_PATTERN.finditer(text)
            if 10 <= sum(char.isdigit() for char in match.group()) <= 15
        )
        for start_char, end_char, subtype in sorted(matches):
            overlapping = [
                index
                for index, item in enumerate(entities)
                if item.start_char < end_char and start_char < item.end_char
            ]
            same_subtype = [
                index
                for index in overlapping
                if entities[index].subtype == subtype
            ]
            exact_span = [
                index
                for index in overlapping
                if entities[index].start_char == start_char
                and entities[index].end_char == end_char
            ]
            candidates = same_subtype or exact_span
            if candidates:
                if set(overlapping) - set(candidates):
                    raise ValueError("Call A 结构化标识符与不同类型实体跨度重叠。")
                primary = candidates[0]
                entities[primary] = PrivacyEntity(
                    entity_id=entities[primary].entity_id,
                    text=text[start_char:end_char],
                    category=EntityCategory.DIRECT,
                    subtype=subtype,
                    start_char=start_char,
                    end_char=end_char,
                )
                for index in reversed(candidates[1:]):
                    del entities[index]
                continue
            if overlapping:
                raise ValueError("Call A 结构化标识符与不同类型实体跨度重叠。")
            entities.append(
                PrivacyEntity(
                    entity_id=f"e{len(entities) + 1}",
                    text=text[start_char:end_char],
                    category=EntityCategory.DIRECT,
                    subtype=subtype,
                    start_char=start_char,
                    end_char=end_char,
                )
            )
        for index, entity in enumerate(entities, start=1):
            entity.entity_id = f"e{index}"
