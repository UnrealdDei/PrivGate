"""最终一次性语义重写。"""

from __future__ import annotations

import re
from time import perf_counter

from ..clients import LLMClient
from ..models import (
    AtomicItem,
    LLMCallTrace,
    PrivacyEntity,
    RewriteDirective,
    RewriteOutcome,
)
from ..utils.json_utils import trace_metadata

_REMOVED_MARKER = "<PRIVATE_REMOVED>"
_PUBLIC_MARKER = "[PRIVATE]"


class RewriteEngine:
    """把 keep/delete 决策落实为一次语义删除式重写。"""

    def __init__(self, client: LLMClient, *, mode: str = "llm"):
        if mode not in {"llm", "mask"}:
            raise ValueError("mode 必须是 'llm' 或 'mask'。")
        self.client = client
        self.mode = mode

    def rewrite(
        self,
        text: str,
        entities: list[PrivacyEntity],
        keep_items: list[AtomicItem],
        delete_items: list[AtomicItem],
    ) -> RewriteOutcome:
        """全局落实删除决定，并可选调用一次 LLM 改善流畅度。"""
        if not delete_items:
            return RewriteOutcome(
                final_text=text,
                directives=[],
                trace=LLMCallTrace(
                    stage="rewrite",
                    prompt_version="privacy_rewrite_v2",
                    **trace_metadata(self.client),
                    attempts=0,
                ),
            )

        directives = self.build_directives(entities, keep_items, delete_items)
        redacted_draft = self._global_mask(
            text, entities, delete_items, _REMOVED_MARKER
        )
        deterministic_mask = redacted_draft.replace(_REMOVED_MARKER, _PUBLIC_MARKER)

        if self.mode == "mask":
            return RewriteOutcome(
                final_text=deterministic_mask,
                directives=directives,
                trace=LLMCallTrace(
                    stage="rewrite",
                    prompt_version="deterministic_mask_v1",
                    **trace_metadata(self.client),
                    attempts=0,
                ),
            )

        prompt = self._build_prompt(redacted_draft)
        started = perf_counter()
        try:
            raw_output = self.client.generate(prompt)
        except Exception as exc:
            latency_ms = (perf_counter() - started) * 1000.0
            return RewriteOutcome(
                final_text=deterministic_mask,
                directives=directives,
                trace=LLMCallTrace(
                    stage="rewrite",
                    prompt_version="privacy_fluency_rewrite_v2",
                    **trace_metadata(self.client),
                    attempts=1,
                    latency_ms=round(latency_ms, 3),
                    fallback_reason=(
                        "rewrite model error; used deterministic mask: "
                        f"{type(exc).__name__}"
                    ),
                ),
            )

        latency_ms = (perf_counter() - started) * 1000.0
        final_text = raw_output.strip().strip('"')
        fallback_reason = self._fallback_reason(final_text, delete_items)

        return RewriteOutcome(
            final_text=deterministic_mask if fallback_reason else final_text,
            directives=directives,
            trace=LLMCallTrace(
                stage="rewrite",
                prompt_version="privacy_fluency_rewrite_v2",
                **trace_metadata(self.client),
                attempts=1,
                latency_ms=round(latency_ms, 3),
                raw_outputs=[raw_output],
                fallback_reason=fallback_reason,
            ),
        )

    @staticmethod
    def _global_mask(
        text: str,
        entities: list[PrivacyEntity],
        delete_items: list[AtomicItem],
        marker: str,
    ) -> str:
        """在原文上查找全部待删事实，并合并重叠区间后统一屏蔽。"""
        unique_facts: dict[str, str] = {}
        for item in delete_items:
            fact = item.text.strip()
            if fact:
                unique_facts.setdefault(fact.casefold(), fact)

        spans: list[tuple[int, int]] = []
        entities_by_id = {entity.entity_id: entity for entity in entities}
        for item in delete_items:
            fact = item.text.strip()
            if not fact:
                continue
            for source_id in item.source_entity_ids:
                entity = entities_by_id.get(source_id)
                if entity is None or not (
                    0 <= entity.start_char < entity.end_char <= len(text)
                ):
                    continue
                source_text = text[entity.start_char : entity.end_char]
                for match in re.finditer(re.escape(fact), source_text, re.IGNORECASE):
                    spans.append(
                        (
                            entity.start_char + match.start(),
                            entity.start_char + match.end(),
                        )
                    )

        facts = sorted(
            unique_facts.values(),
            key=lambda value: (-len(value), value.casefold(), value),
        )
        for fact in facts:
            escaped = re.escape(fact)
            single_token = not any(char.isspace() for char in fact)
            if (
                fact.isascii()
                and single_token
                and (fact[0].isalnum() or fact[0] == "_")
            ):
                escaped = rf"(?<!\w){escaped}"
            if (
                fact.isascii()
                and single_token
                and (fact[-1].isalnum() or fact[-1] == "_")
            ):
                escaped = rf"{escaped}(?!\w)"
            pattern = re.compile(escaped, re.IGNORECASE)
            spans.extend((match.start(), match.end()) for match in pattern.finditer(text))

        merged: list[tuple[int, int]] = []
        for start, end in sorted(spans):
            if merged and start < merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))

        masked = text
        for start, end in reversed(merged):
            masked = masked[:start] + marker + masked[end:]
        return masked

    @staticmethod
    def _fallback_reason(
        final_text: str, delete_items: list[AtomicItem]
    ) -> str | None:
        if not final_text:
            return "empty rewrite output; used deterministic mask"
        if _REMOVED_MARKER.casefold() in final_text.casefold():
            return "internal marker remained; used deterministic mask"
        for item in delete_items:
            fact = item.text.strip()
            if fact and re.search(re.escape(fact), final_text, re.IGNORECASE):
                return "deleted fact reappeared; used deterministic mask"
        return None

    def build_directives(
        self,
        entities: list[PrivacyEntity],
        keep_items: list[AtomicItem],
        delete_items: list[AtomicItem],
    ) -> list[RewriteDirective]:
        """把原子级决策折叠为不重叠的源实体编辑记录。"""
        deleted_source_ids = {
            source_id for item in delete_items for source_id in item.source_entity_ids
        }
        keep_by_source: dict[str, list[str]] = {}
        for item in keep_items:
            for source_id in item.source_entity_ids:
                keep_by_source.setdefault(source_id, []).append(item.text)
        delete_by_source: dict[str, list[str]] = {}
        for item in delete_items:
            for source_id in item.source_entity_ids:
                delete_by_source.setdefault(source_id, []).append(item.text)

        directives: list[RewriteDirective] = []
        for entity in entities:
            if entity.entity_id not in deleted_source_ids:
                continue
            keep_fragments = list(
                dict.fromkeys(
                    fragment
                    for fragment in keep_by_source.get(entity.entity_id, [])
                    if fragment and fragment in entity.text
                )
            )
            mode = "replace" if keep_fragments else "delete"
            target_text = ""
            if mode == "replace":
                target_text = entity.text
                delete_fragments = list(
                    dict.fromkeys(delete_by_source.get(entity.entity_id, []))
                )
                delete_fragments.sort(key=lambda value: (-len(value), value))
                for fragment in delete_fragments:
                    target_text = target_text.replace(fragment, _REMOVED_MARKER)
            directives.append(
                RewriteDirective(
                    source_entity_id=entity.entity_id,
                    source_text=entity.text,
                    start_char=entity.start_char,
                    end_char=entity.end_char,
                    mode=mode,
                    target_text=target_text,
                    notes=(
                        "保留同源必要原子片段" if mode == "replace" else f"删除 {entity.subtype}"
                    ),
                )
            )
        return directives

    def _build_prompt(self, redacted_draft: str) -> str:
        """构建适合小模型的一次流畅化提示词。"""
        return f"""### PRIVACY_FLUENCY_REWRITE_V2 ###
你只负责把已经屏蔽隐私的用户消息改得通顺。

规则：
1. 删除 <PRIVATE_REMOVED> 及其造成的不完整短语。
2. 不得恢复或猜测任何被删隐私；保留剩余任务意图和细节。
3. 只做必要的语法调整，不要回答用户任务。
4. 只返回改写后的用户消息，不要解释，也不要保留内部标记。

【已预删除的草稿】
{redacted_draft}

【重写后的消息】
"""
