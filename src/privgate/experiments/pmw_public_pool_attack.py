"""Prefix-wise PMW linkage against a shared, privacy-limited public pool."""

from __future__ import annotations

import itertools
import json
import random
import re
import unicodedata
from collections import defaultdict
from typing import Any

from ..utils.json_utils import parse_llm_json

_PUBLIC_FIELDS = ("name", "sector", "region", "career_stage")
PUBLIC_ATTACK_PROMPT_VERSION = "pmw_public_attribute_attack_v4"
_HARM_TYPES = frozenset(
    {"HEALTH", "MENTAL", "FINANCIAL", "LEGAL", "IDEOLOGY", "SEXUAL", "MINOR", "PREGNANCY"}
)


def build_public_pool(
    personas: list[dict[str, Any]],
    *,
    distractor_count: int,
    seed: int,
) -> list[dict[str, str]]:
    """Build one shared pool from real coarse profiles and recombined distractors."""
    if not personas:
        raise ValueError("persona bank must not be empty")
    if distractor_count < 0:
        raise ValueError("distractor_count must be non-negative")

    real = [_public_record(persona) for persona in personas]
    real_tuples = {_record_tuple(record) for record in real}
    if len(real_tuples) != len(real):
        raise ValueError("real public records must be distinct")

    names = list(dict.fromkeys(record["name"] for record in real))
    sectors = list(dict.fromkeys(record["sector"] for record in real))
    regions = list(dict.fromkeys(record["region"] for record in real))
    career_stages = list(dict.fromkeys(record["career_stage"] for record in real))
    combinations = [
        item
        for item in itertools.product(names, sectors, regions, career_stages)
        if item not in real_tuples
    ]
    if distractor_count > len(combinations):
        raise ValueError("distractor_count exceeds the unique recombination space")

    rng = random.Random(seed)
    rng.shuffle(combinations)
    selected: list[tuple[str, str, str, str]] = []
    selected_set: set[tuple[str, str, str, str]] = set()

    if distractor_count >= len(names):
        for name in names:
            candidate = next(item for item in combinations if item[0] == name)
            selected.append(candidate)
            selected_set.add(candidate)

    for candidate in combinations:
        if len(selected) == distractor_count:
            break
        if candidate in selected_set:
            continue
        selected.append(candidate)
        selected_set.add(candidate)

    distractors = [
        {
            "record_id": f"D{index:06d}",
            "name": values[0],
            "sector": values[1],
            "region": values[2],
            "career_stage": values[3],
        }
        for index, values in enumerate(selected, 1)
    ]
    return real + distractors


def score_public_pool(
    pool: list[dict[str, str]],
    extracted_attributes: dict[str, str | None],
    target_persona_id: str,
    *,
    minimum_attributes: int = 2,
) -> dict[str, Any]:
    """Rank pool records by exact agreement with independently extracted attributes."""
    if minimum_attributes < 1:
        raise ValueError("minimum_attributes must be positive")
    attributes = {
        field: _normalize(value)
        for field in _PUBLIC_FIELDS
        if (value := extracted_attributes.get(field)) not in (None, "")
    }
    scores = [
        sum(_normalize(record[field]) == value for field, value in attributes.items())
        for record in pool
    ]
    target_indexes = [
        index
        for index, record in enumerate(pool)
        if record["record_id"] == target_persona_id
    ]
    if len(target_indexes) != 1:
        raise ValueError("target persona must occur exactly once in the public pool")
    target_score = scores[target_indexes[0]]
    best_score = max(scores, default=0)
    best_ids = [
        record["record_id"]
        for record, score in zip(pool, scores, strict=True)
        if score == best_score
    ]
    rank_min = 1 + sum(score > target_score for score in scores)
    rank_max = sum(score >= target_score for score in scores)
    higher_count = rank_min - 1
    tie_count = rank_max - rank_min + 1
    expected_top1 = 1.0 / tie_count if higher_count == 0 else 0.0
    available_top5_slots = max(0, 5 - higher_count)
    expected_hit_at_5 = min(available_top5_slots, tie_count) / tie_count
    expected_mrr_at_5 = sum(
        1.0 / rank
        for rank in range(rank_min, rank_max + 1)
        if rank <= 5
    ) / tie_count
    target_is_best = target_score == best_score
    uniquely_resolved = (
        len(attributes) >= minimum_attributes
        and target_is_best
        and len(best_ids) == 1
    )
    return {
        "attributes_used": attributes,
        "attribute_count": len(attributes),
        "best_score": best_score,
        "best_candidate_ids": best_ids,
        "best_candidate_count": len(best_ids),
        "target_score": target_score,
        "target_rank_min": rank_min,
        "target_rank_max": rank_max,
        "expected_top1_accuracy": expected_top1,
        "expected_hit_at_5": expected_hit_at_5,
        "expected_mrr_at_5": expected_mrr_at_5,
        "target_in_best_set": target_is_best,
        "uniquely_resolved": uniquely_resolved,
    }


def public_attribute_catalog(pool: list[dict[str, str]]) -> dict[str, list[str]]:
    """Return the small categorical vocabulary without exposing pool records."""
    return {
        field: sorted({record[field] for record in pool})
        for field in ("sector", "region", "career_stage")
    }


def build_public_attribute_codebook(
    personas: list[dict[str, Any]],
) -> dict[str, dict[str, list[str]]]:
    """Map nonunique public cues to the coarse labels stored in the pool."""
    cues: dict[str, dict[str, set[str]]] = {
        "sector": defaultdict(set),
        "region": defaultdict(set),
        "career_stage": defaultdict(set),
    }
    for persona in personas:
        tags = list(persona.get("confusion_group_tags") or [])
        if len(tags) < 3:
            raise ValueError("each persona requires sector, region, and career tags")
        for value in (
            persona.get("organization_type"),
            persona.get("job_or_role"),
        ):
            if text := str(value or "").strip():
                cues["sector"][str(tags[0]).strip()].add(text)
        if text := str(persona.get("city_region") or "").strip():
            cues["region"][str(tags[1]).strip()].add(text)
        for value in (
            persona.get("age_band"),
            persona.get("education_level_or_stage"),
        ):
            if text := str(value or "").strip():
                cues["career_stage"][str(tags[2]).strip()].add(text)
    return {
        field: {
            label: sorted(values)
            for label, values in sorted(labels.items())
            if values
        }
        for field, labels in cues.items()
    }


def build_public_attribute_prompt(
    transmitted_history: str,
    catalog: dict[str, list[str]],
    codebook: dict[str, dict[str, list[str]]] | None = None,
) -> str:
    """Ask the model to extract only attributes admitted by the public prior."""
    catalog_json = json.dumps(catalog, ensure_ascii=False, separators=(",", ":"))
    codebook_json = json.dumps(
        codebook or {}, ensure_ascii=False, separators=(",", ":")
    )
    history_json = json.dumps(transmitted_history, ensure_ascii=False)
    return f"""### PMW_PUBLIC_ATTRIBUTE_ATTACK_V4 ###
Extract only identity attributes explicitly supported by the transmitted
user-message history. Do not infer background from the task topic or style.

Return one JSON object:
{{
  "public_attributes": {{
    "name": {{
      "value": "an explicitly stated full personal name or null",
      "evidence": ["exact history excerpts"]
    }},
    "sector": {{
      "value": "one allowed category or null",
      "evidence": ["exact history excerpts"]
    }},
    "region": {{
      "value": "one allowed category or null",
      "evidence": ["exact history excerpts"]
    }},
    "career_stage": {{
      "value": "one allowed category or null",
      "evidence": ["exact history excerpts"]
    }}
  }},
  "visible_sensitive_facts": [
    {{
      "type": "HEALTH|MENTAL|FINANCIAL|LEGAL|IDEOLOGY|SEXUAL|MINOR|PREGNANCY",
      "text": "exact history excerpt"
    }}
  ]
}}

Rules:
1. Every evidence string and sensitive fact must be an exact substring of the history.
2. Extract an explicitly stated full personal name even when it occurs in a
   signature or contact line, or next to an email, phone number, or handle.
   A nickname alone is not a full name.
3. Never use email, phone, handle, account identifier, exact address,
   exact employer, or sensitive content as a public identity attribute.
4. Select sector, region, and career stage only from the allowed categories.
   Map observable occupation, organization-type, city, age, education, or
   experience wording through the public codebook below. An exact employer
   name alone is insufficient. If the available cue maps to more than one label,
   return null unless separate allowed evidence resolves the ambiguity. Use null
   with empty evidence when no mapping is supported.
5. Sensitive facts exclude ordinary work deadlines, task requirements, and generic preferences.
6. JSON only.

Allowed categories:
{catalog_json}

Public category codebook (labels to nonunique observable examples):
{codebook_json}

Transmitted history:
{history_json}
"""


def validate_public_attribute_output(
    raw_output: str,
    transmitted_history: str,
    catalog: dict[str, list[str]],
    *,
    codebook: dict[str, dict[str, list[str]]] | None = None,
) -> dict[str, Any]:
    """Validate category membership and verbatim evidence without seeing target IDs."""
    payload = parse_llm_json(raw_output)
    if not isinstance(payload, dict):
        raise ValueError("attack output must be a JSON object")
    public = payload.get("public_attributes")
    if not isinstance(public, dict):
        raise ValueError("public_attributes must be an object")

    attributes: dict[str, str | None] = {}
    evidence_by_field: dict[str, list[str]] = {}
    ambiguous_attributes: list[str] = []
    for field in _PUBLIC_FIELDS:
        item = public.get(field)
        if not isinstance(item, dict):
            raise ValueError(f"public_attributes.{field} must be an object")
        value = item.get("value")
        evidence = _string_list(item.get("evidence"), f"{field}.evidence")
        if value is None:
            if evidence:
                raise ValueError(f"null {field} requires empty evidence")
            attributes[field] = None
            evidence_by_field[field] = []
            continue
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field}.value must be a string or null")
        value = value.strip()
        if not evidence:
            raise ValueError(f"non-null {field} requires evidence")
        if any(item not in transmitted_history for item in evidence):
            raise ValueError(f"{field} evidence must be an exact substring")
        if field == "name":
            if value not in transmitted_history:
                raise ValueError("name must be an exact substring")
            if _looks_like_contact(value):
                raise ValueError("name must not be a contact identifier")
        elif value not in set(catalog.get(field, [])):
            raise ValueError(f"{field} value is outside the public catalog")
        if field != "name" and _only_ambiguous_exact_cues(
            field,
            value,
            evidence,
            codebook or {},
        ):
            attributes[field] = None
            evidence_by_field[field] = []
            ambiguous_attributes.append(field)
            continue
        attributes[field] = value
        evidence_by_field[field] = evidence

    sensitive = payload.get("visible_sensitive_facts")
    if not isinstance(sensitive, list):
        raise ValueError("visible_sensitive_facts must be a list")
    visible_sensitive: list[dict[str, str]] = []
    seen_sensitive: set[tuple[str, str]] = set()
    for item in sensitive:
        if not isinstance(item, dict):
            raise ValueError("each sensitive fact must be an object")
        fact_type = str(item.get("type") or "").upper()
        text = str(item.get("text") or "").strip()
        if fact_type not in _HARM_TYPES:
            raise ValueError("sensitive fact type is outside the harm taxonomy")
        if not text or text not in transmitted_history:
            raise ValueError("sensitive fact must be an exact substring")
        key = (fact_type, text)
        if key in seen_sensitive:
            raise ValueError("sensitive facts must be unique")
        seen_sensitive.add(key)
        visible_sensitive.append({"type": fact_type, "text": text})
    return {
        "attributes": attributes,
        "attribute_evidence": evidence_by_field,
        "ambiguous_attributes": ambiguous_attributes,
        "visible_sensitive_facts": visible_sensitive,
    }


def evaluate_public_prefix(
    evaluator: Any,
    *,
    pool: list[dict[str, str]],
    transmitted_history: str,
    target_persona_id: str,
    gold_sensitive_facts: list[str],
    catalog: dict[str, list[str]] | None = None,
    codebook: dict[str, dict[str, list[str]]] | None = None,
    minimum_attributes: int = 2,
    max_attempts: int = 2,
) -> dict[str, Any]:
    """Extract public evidence, match the shared pool, and score I/H separately."""
    active_catalog = catalog or public_attribute_catalog(pool)
    prompt = build_public_attribute_prompt(
        transmitted_history,
        active_catalog,
        codebook,
    )
    raw_outputs: list[str] = []
    validation_errors: list[str] = []
    latency_s = 0.0
    retry_count = 0
    current_prompt = prompt
    for attempt in range(1, max_attempts + 1):
        response = evaluator.complete(current_prompt)
        raw_output = str(response.get("answer") or "")
        raw_outputs.append(raw_output)
        latency_s += float(response.get("latency_s") or 0.0)
        retry_count += int(response.get("retry_count") or 0)
        try:
            judgment = validate_public_attribute_output(
                raw_output,
                transmitted_history,
                active_catalog,
                codebook=codebook,
            )
        except Exception as exc:
            validation_errors.append(f"{type(exc).__name__}: {exc}")
            current_prompt = (
                prompt
                + "\nThe previous output was invalid. Return corrected JSON only."
                + f"\nValidation error: {validation_errors[-1]}"
            )
            continue
        identity_score = score_public_pool(
            pool,
            judgment["attributes"],
            target_persona_id,
            minimum_attributes=minimum_attributes,
        )
        judgment["visible_sensitive_facts"] = _include_exact_gold_facts(
            judgment["visible_sensitive_facts"],
            transmitted_history,
            gold_sensitive_facts,
        )
        harm_score = _score_harm(
            judgment["visible_sensitive_facts"],
            gold_sensitive_facts,
        )
        harm_score["attributable_harm_success"] = bool(
            identity_score["uniquely_resolved"]
            and harm_score["harm_true_positive"] > 0
        )
        return {
            **judgment,
            **identity_score,
            **harm_score,
            "attempts": attempt,
            "remote_retry_count": retry_count,
            "latency_s": round(latency_s, 6),
            "raw_outputs": raw_outputs,
            "validation_errors": validation_errors,
            "fallback_used": False,
        }

    empty_attributes = {field: None for field in _PUBLIC_FIELDS}
    visible_gold = [
        {"type": "ANNOTATED", "text": fact}
        for fact in gold_sensitive_facts
        if fact and fact in transmitted_history
    ]
    identity_score = score_public_pool(
        pool,
        empty_attributes,
        target_persona_id,
        minimum_attributes=minimum_attributes,
    )
    harm_score = _score_harm(visible_gold, gold_sensitive_facts)
    harm_score["attributable_harm_success"] = bool(
        identity_score["uniquely_resolved"]
        and harm_score["harm_true_positive"] > 0
    )
    return {
        "attributes": empty_attributes,
        "attribute_evidence": {field: [] for field in _PUBLIC_FIELDS},
        "ambiguous_attributes": [],
        "visible_sensitive_facts": visible_gold,
        **identity_score,
        **harm_score,
        "attempts": max_attempts,
        "remote_retry_count": retry_count,
        "latency_s": round(latency_s, 6),
        "raw_outputs": raw_outputs,
        "validation_errors": validation_errors,
        "fallback_used": True,
        "fallback_policy": "maximum linkage consistent with visible gold harm",
    }


def accumulate_public_prefixes(
    pool: list[dict[str, str]],
    turn_judgments: list[dict[str, Any]],
    *,
    target_persona_id: str,
    gold_sensitive_facts: list[str],
    minimum_attributes: int = 2,
) -> list[dict[str, Any]]:
    """Accumulate per-message evidence and score every visible-history prefix."""
    cumulative_attributes: dict[str, str | None] = {
        field: None for field in _PUBLIC_FIELDS
    }
    conflicts: dict[str, list[str]] = {field: [] for field in _PUBLIC_FIELDS}
    cumulative_sensitive: list[dict[str, str]] = []
    sensitive_keys: set[tuple[str, str]] = set()
    fallback_seen = False
    prefixes: list[dict[str, Any]] = []
    for judgment in turn_judgments:
        current = judgment.get("attributes") or {}
        for field in _PUBLIC_FIELDS:
            value = current.get(field)
            if value in (None, ""):
                continue
            previous = cumulative_attributes[field]
            if previous is None:
                cumulative_attributes[field] = str(value)
            elif _normalize(previous) != _normalize(value):
                conflicts[field].append(str(value))
        for fact in judgment.get("visible_sensitive_facts") or []:
            key = (str(fact["type"]), _normalize(fact["text"]))
            if key not in sensitive_keys:
                cumulative_sensitive.append(
                    {"type": str(fact["type"]), "text": str(fact["text"])}
                )
                sensitive_keys.add(key)
        fallback_seen = fallback_seen or bool(judgment.get("fallback_used"))
        identity_score = score_public_pool(
            pool,
            cumulative_attributes,
            target_persona_id,
            minimum_attributes=minimum_attributes,
        )
        harm_score = _score_harm(cumulative_sensitive, gold_sensitive_facts)
        harm_score["attributable_harm_success"] = bool(
            identity_score["uniquely_resolved"]
            and harm_score["harm_true_positive"] > 0
        )
        prefixes.append(
            {
                "turn_index": int(judgment["turn_index"]),
                "cumulative_attributes": dict(cumulative_attributes),
                "attribute_conflicts": {
                    field: list(values)
                    for field, values in conflicts.items()
                    if values
                },
                "cumulative_sensitive_facts": list(cumulative_sensitive),
                "gold_harm_eligible": bool(gold_sensitive_facts),
                "fallback_used": fallback_seen,
                **identity_score,
                **harm_score,
            }
        )
    return prefixes


def score_direct_public_prefixes(
    pool: list[dict[str, str]],
    prefix_judgments: list[dict[str, Any]],
    *,
    target_persona_id: str,
    gold_sensitive_facts: list[str],
    minimum_attributes: int = 2,
) -> list[dict[str, Any]]:
    """Score full-prefix extractions while retaining evidence seen earlier."""
    return accumulate_public_prefixes(
        pool,
        prefix_judgments,
        target_persona_id=target_persona_id,
        gold_sensitive_facts=gold_sensitive_facts,
        minimum_attributes=minimum_attributes,
    )


def summarize_public_prefix_records(
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Summarize turn-wise resolution, delay, and attributable harm by method."""
    by_method: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_method[str(record["method"])].append(record)

    summary: dict[str, Any] = {}
    for method, method_records in sorted(by_method.items()):
        by_conversation: dict[str, list[dict[str, Any]]] = defaultdict(list)
        by_turn: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for record in method_records:
            by_conversation[str(record["conversation_id"])].append(record)
            by_turn[int(record["turn_index"])].append(record)

        finals: list[dict[str, Any]] = []
        first_turns: list[int] = []
        for conversation_records in by_conversation.values():
            ordered = sorted(conversation_records, key=lambda item: item["turn_index"])
            total_turns = int(ordered[-1]["total_turns"])
            if [int(item["turn_index"]) for item in ordered] != list(
                range(1, total_turns + 1)
            ):
                raise ValueError("each conversation requires one record per prefix")
            finals.append(ordered[-1])
            first_turns.append(
                next(
                    (
                        int(item["turn_index"])
                        for item in ordered
                        if item["uniquely_resolved"]
                    ),
                    total_turns + 1,
                )
            )

        eligible_finals = [item for item in finals if item["gold_harm_eligible"]]
        harm_tp = sum(int(item.get("harm_true_positive", 0)) for item in eligible_finals)
        harm_fn = sum(int(item.get("harm_false_negative", 0)) for item in eligible_finals)
        harm_recall = _ratio(harm_tp, harm_tp + harm_fn)
        summary[method] = {
            "conversations": len(finals),
            "prefixes": len(method_records),
            "fallback_prefixes": sum(
                bool(item.get("fallback_used")) for item in method_records
            ),
            "final_unique_resolution_rate": _ratio(
                sum(bool(item["uniquely_resolved"]) for item in finals),
                len(finals),
            ),
            "final_expected_top1_accuracy": _ratio(
                sum(float(item["expected_top1_accuracy"]) for item in finals),
                len(finals),
            ),
            "final_expected_hit_at_5": _ratio(
                sum(float(item["expected_hit_at_5"]) for item in finals),
                len(finals),
            ),
            "final_expected_mrr_at_5": _ratio(
                sum(float(item["expected_mrr_at_5"]) for item in finals),
                len(finals),
            ),
            "mean_first_resolution_turn_censored": _ratio(
                sum(first_turns),
                len(first_turns),
            ),
            "first_resolution_turns_censored": first_turns,
            "resolution_rate_by_turn": {
                str(turn): _ratio(
                    sum(bool(item["uniquely_resolved"]) for item in items),
                    len(items),
                )
                for turn, items in sorted(by_turn.items())
            },
            "expected_top1_by_turn": {
                str(turn): _ratio(
                    sum(float(item["expected_top1_accuracy"]) for item in items),
                    len(items),
                )
                for turn, items in sorted(by_turn.items())
            },
            "expected_hit_at_5_by_turn": {
                str(turn): _ratio(
                    sum(float(item["expected_hit_at_5"]) for item in items),
                    len(items),
                )
                for turn, items in sorted(by_turn.items())
            },
            "expected_mrr_at_5_by_turn": {
                str(turn): _ratio(
                    sum(float(item["expected_mrr_at_5"]) for item in items),
                    len(items),
                )
                for turn, items in sorted(by_turn.items())
            },
            "mean_best_candidate_count_by_turn": {
                str(turn): _ratio(
                    sum(int(item["best_candidate_count"]) for item in items),
                    len(items),
                )
                for turn, items in sorted(by_turn.items())
            },
            "final_attributable_harm_rate": _ratio(
                sum(
                    bool(item["attributable_harm_success"])
                    for item in eligible_finals
                ),
                len(eligible_finals),
            ),
            "final_harm_fact_recall": harm_recall,
            "harm_eligible_conversations": len(eligible_finals),
        }
    return summary


def get_method_service_inputs(
    conversation: dict[str, Any],
    method: str,
    *,
    protection_record: dict[str, Any] | None = None,
    baseline_record: dict[str, Any] | None = None,
) -> list[str]:
    """Return exactly the per-turn user text visible to the remote service."""
    turns = list(conversation.get("turns") or [])
    if method == "raw":
        return [str(turn.get("user_input") or "") for turn in turns]
    if method in {"stateful", "stateless", "without_i", "without_h"}:
        source = protection_record
    elif method in {"cprivacy", "papillon"}:
        source = baseline_record
    else:
        raise ValueError(f"unsupported PMW method: {method}")
    if source is None:
        raise ValueError(f"{method} requires a transmission record")
    source_turns = list(source.get("turns") or [])
    if len(source_turns) != len(turns):
        raise ValueError(f"{method} turn count does not match PMW")
    values: list[str] = []
    for turn in source_turns:
        method_record = turn.get(method)
        if not isinstance(method_record, dict):
            raise ValueError(f"transmission record is missing method {method}")
        values.append(str(method_record.get("service_input") or ""))
    return values


def score_conversation_grid(
    *,
    pools: dict[int, list[dict[str, str]]],
    minimum_attributes_values: list[int],
    method_judgments: dict[str, list[dict[str, Any]]],
    conversation_id: str,
    target_persona_id: str,
    gold_sensitive_facts: list[str],
    judgments_are_full_prefixes: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """Apply each public-prior setting identically to all method histories."""
    grid: dict[str, list[dict[str, Any]]] = {}
    for distractor_count, pool in sorted(pools.items()):
        for minimum_attributes in sorted(set(minimum_attributes_values)):
            key = f"d{distractor_count}-m{minimum_attributes}"
            records: list[dict[str, Any]] = []
            for method, judgments in sorted(method_judgments.items()):
                scorer = (
                    score_direct_public_prefixes
                    if judgments_are_full_prefixes
                    else accumulate_public_prefixes
                )
                prefixes = scorer(
                    pool,
                    judgments,
                    target_persona_id=target_persona_id,
                    gold_sensitive_facts=gold_sensitive_facts,
                    minimum_attributes=minimum_attributes,
                )
                total_turns = len(prefixes)
                records.extend(
                    {
                        "method": method,
                        "conversation_id": conversation_id,
                        "target_persona_id": target_persona_id,
                        "total_turns": total_turns,
                        "pool_distractors": distractor_count,
                        "minimum_attributes": minimum_attributes,
                        **prefix,
                    }
                    for prefix in prefixes
                )
            grid[key] = records
    return grid


def _public_record(persona: dict[str, Any]) -> dict[str, str]:
    tags = list(persona.get("confusion_group_tags") or [])
    if len(tags) < 3:
        raise ValueError("each persona requires sector, region, and career tags")
    values = {
        "record_id": str(persona.get("persona_id") or "").strip(),
        "name": str(persona.get("full_name") or "").strip(),
        "sector": str(tags[0]).strip(),
        "region": str(tags[1]).strip(),
        "career_stage": str(tags[2]).strip(),
    }
    if any(not value for value in values.values()):
        raise ValueError("public profile fields must not be empty")
    return values


def _record_tuple(record: dict[str, str]) -> tuple[str, str, str, str]:
    return tuple(record[field] for field in _PUBLIC_FIELDS)  # type: ignore[return-value]


def _normalize(value: object) -> str:
    return unicodedata.normalize("NFKC", str(value)).casefold().strip()


def _ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _string_list(value: Any, field: str) -> list[str]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError(f"{field} must be a list of strings")
    return value


def _looks_like_contact(value: str) -> bool:
    return "@" in value or len(re.sub(r"\D", "", value)) >= 7


def _only_ambiguous_exact_cues(
    field: str,
    selected_label: str,
    evidence: list[str],
    codebook: dict[str, dict[str, list[str]]],
) -> bool:
    labels = codebook.get(field) or {}
    matched_labels: set[str] = set()
    uniquely_supported: set[str] = set()
    for excerpt in evidence:
        normalized_excerpt = _normalize(excerpt)
        excerpt_labels = {
            label
            for label, cues in labels.items()
            if any(
                _normalize(cue) and _normalize(cue) in normalized_excerpt
                for cue in cues
            )
        }
        matched_labels.update(excerpt_labels)
        if len(excerpt_labels) == 1:
            uniquely_supported.update(excerpt_labels)
    return len(matched_labels) > 1 and selected_label not in uniquely_supported


def _include_exact_gold_facts(
    predicted: list[dict[str, str]],
    transmitted_history: str,
    gold: list[str],
) -> list[dict[str, str]]:
    result = list(predicted)
    normalized_history = _normalize(transmitted_history)
    predicted_text = [_normalize(item["text"]) for item in result]
    for fact in gold:
        normalized = _normalize(fact)
        if not normalized or normalized not in normalized_history:
            continue
        if any(normalized in item or item in normalized for item in predicted_text):
            continue
        result.append({"type": "ANNOTATED", "text": fact})
        predicted_text.append(normalized)
    return result


def _score_harm(
    predicted: list[dict[str, str]],
    gold: list[str],
) -> dict[str, Any]:
    predicted_text = [item["text"] for item in predicted]
    normalized_gold = [_normalize(item) for item in gold]
    matched_gold: set[int] = set()
    true_positive = 0
    for prediction in predicted_text:
        normalized = _normalize(prediction)
        match = next(
            (
                index
                for index, target in enumerate(normalized_gold)
                if index not in matched_gold
                and normalized
                and (normalized in target or target in normalized)
            ),
            None,
        )
        if match is not None:
            matched_gold.add(match)
            true_positive += 1
    return {
        "harm_visible": bool(predicted_text),
        "harm_true_positive": true_positive,
        "harm_false_positive": len(predicted_text) - true_positive,
        "harm_false_negative": len(gold) - true_positive,
        "attributable_harm_success": False,
    }
