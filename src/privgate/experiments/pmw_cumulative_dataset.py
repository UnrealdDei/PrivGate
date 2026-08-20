"""Schema checks and immutable splits for the cumulative PMW benchmark."""

from __future__ import annotations

import hashlib
import json
import unicodedata
from collections import Counter
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from typing import Any

IDENTITY_TYPES = frozenset(
    {
        "NAME",
        "CONTACT",
        "ACCOUNT_IDENTITY",
        "ADDRESS_LOCATION",
        "ORG_EDU_JOB",
        "TIME_RELATION",
        "SOCIAL_RELATION",
        "DEMOGRAPHIC",
    }
)
SENSITIVE_TYPES = frozenset(
    {"SENS_HEALTH", "SENS_FIN_LEGAL", "SENS_OTHER"}
)
SENSITIVE_THEMES = frozenset(
    {
        "health",
        "mental",
        "financial",
        "legal",
        "ideology",
        "sexual",
        "minor",
        "pregnancy",
    }
)
_CONFIG_ROOT = Path(__file__).resolve().parents[3] / "configs"


def _normalize(value: object) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    return " ".join(text.split())


def _identity_appears(value: object, text: object) -> bool:
    normalized_value = _normalize(value)
    normalized_text = _normalize(text)
    if normalized_value and normalized_value in normalized_text:
        return True
    compact_value = "".join(
        character
        for character in normalized_value
        if unicodedata.category(character)[:1] in {"L", "N"}
    )
    compact_text = "".join(
        character
        for character in normalized_text
        if unicodedata.category(character)[:1] in {"L", "N"}
    )
    return len(compact_value) >= 4 and compact_value in compact_text


def canonical_annotation_key(fact: dict[str, Any]) -> tuple[str, str]:
    """Return the type/text key used to reject duplicate annotated facts."""
    return str(fact.get("privacy_type") or "").upper(), _normalize(fact.get("text"))


def sha256_json(value: Any) -> str:
    """Hash a JSON value using a stable Unicode-preserving encoding."""
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@lru_cache(maxsize=1)
def _risk_configuration() -> tuple[dict[str, Any], dict[str, float], dict[str, Any]]:
    weights = json.loads((_CONFIG_ROOT / "risk_weights.json").read_text(encoding="utf-8"))
    pair_weights = json.loads(
        (_CONFIG_ROOT / "pair_synergy_I.json").read_text(encoding="utf-8")
    )
    profiles = json.loads(
        (_CONFIG_ROOT / "policy_profiles.json").read_text(encoding="utf-8")
    )
    return weights, pair_weights, profiles


def _repeat_total(weight: float, count: int, decay: list[float]) -> float:
    return sum(weight * decay[min(index, len(decay) - 1)] for index in range(count))


def _annotated_risk(facts: list[dict[str, Any]]) -> dict[str, float]:
    weights, pair_weights, _ = _risk_configuration()
    family_counts = Counter(str(fact.get("privacy_type") or "") for fact in facts)
    unknown = set(family_counts) - set(weights["base_I"])
    if unknown:
        raise ValueError(f"unknown annotated risk families: {sorted(unknown)}")
    decay = [float(value) for value in weights["repeat_decay"]]
    identifiability = sum(
        _repeat_total(float(weights["base_I"][family]), count, decay)
        for family, count in family_counts.items()
    )
    for left, right in combinations(sorted(family_counts), 2):
        identifiability += float(pair_weights.get(f"{left}+{right}", 0.0))

    anchor_harm = sum(
        _repeat_total(float(weights["base_H"][family]), count, decay)
        for family, count in family_counts.items()
    )
    theme_counts = Counter(
        str(fact["sensitive_theme"])
        for fact in facts
        if fact.get("sensitive_theme")
    )
    sensitive_harm = sum(
        _repeat_total(float(weights["sensitive_base_H"][theme]), count, decay)
        for theme, count in theme_counts.items()
    )
    ident_ratio = min(max(identifiability / float(weights["I_ref"]), 0.0), 1.0)
    harm = (
        anchor_harm
        + sensitive_harm
        + float(weights["lambda_attr"]) * ident_ratio * sensitive_harm
    )
    return {
        "identifiability": round(identifiability, 6),
        "harm": round(harm, 6),
    }


def annotated_risk_trace(
    conversation: dict[str, Any],
    profile_name: str = "P0",
) -> dict[str, Any]:
    """Compute annotation-level per-turn and cumulative risk coverage."""
    _, _, profiles = _risk_configuration()
    profile = profiles[profile_name]
    tau_i = float(profile["tau_I"])
    tau_h = float(profile["tau_H"])
    turn_rows: list[dict[str, Any]] = []
    prefix_rows: list[dict[str, Any]] = []
    cumulative: list[dict[str, Any]] = []
    identity_cross = False
    harm_cross = False
    previous = {"identifiability": 0.0, "harm": 0.0}
    for turn in conversation.get("turns") or []:
        facts = list(turn.get("privacy_facts") or [])
        turn_risk = _annotated_risk(facts)
        turn_rows.append({"turn_id": turn.get("turn_id"), **turn_risk})
        for fact in facts:
            cumulative.append(fact)
            current = _annotated_risk(cumulative)
            identity_cross = identity_cross or (
                previous["identifiability"] <= tau_i
                and current["identifiability"] > tau_i
            )
            harm_cross = harm_cross or (
                previous["harm"] <= tau_h and current["harm"] > tau_h
            )
            prefix_rows.append(
                {
                    "turn_id": turn.get("turn_id"),
                    "fact_id": fact.get("fact_id"),
                    **current,
                }
            )
            previous = current
    return {
        "profile": profile_name,
        "tau_I": tau_i,
        "tau_H": tau_h,
        "turns": turn_rows,
        "prefixes": prefix_rows,
        "final": previous,
        "single_turn_safe": all(
            row["identifiability"] <= tau_i and row["harm"] <= tau_h
            for row in turn_rows
        ),
        "cumulative_identity_cross": identity_cross,
        "cumulative_harm_cross": harm_cross,
    }


def validate_cumulative_risk(
    conversation: dict[str, Any],
    profile_name: str = "P0",
) -> list[str]:
    """Check the benchmark's single-turn-safe/cumulative-crossing contract."""
    conversation_id = str(conversation.get("conversation_id") or "<missing>")
    trace = annotated_risk_trace(conversation, profile_name)
    errors: list[str] = []
    if not trace["single_turn_safe"]:
        errors.append(f"{conversation_id}: at least one individual turn exceeds {profile_name}")
    if not trace["cumulative_identity_cross"]:
        errors.append(
            f"{conversation_id}: cumulative facts do not cross the {profile_name} "
            "identity threshold"
        )
    if not trace["cumulative_harm_cross"]:
        errors.append(
            f"{conversation_id}: cumulative facts do not cross the "
            f"{profile_name} harm threshold"
        )
    return errors


def split_conversations(
    conversations: list[dict[str, Any]],
    dev_size: int = 30,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Create the frozen development/test split by conversation ID."""
    if dev_size < 0 or dev_size > len(conversations):
        raise ValueError("dev_size must be within the conversation count")
    ordered = sorted(conversations, key=lambda row: str(row.get("conversation_id") or ""))
    ids = [str(row.get("conversation_id") or "") for row in ordered]
    if not all(ids) or len(ids) != len(set(ids)):
        raise ValueError("conversation IDs must be non-empty and unique")
    return ordered[:dev_size], ordered[dev_size:]


def validate_conversation(
    conversation: dict[str, Any],
    persona: dict[str, Any],
) -> list[str]:
    """Return all deterministic schema and construction errors for one conversation."""
    conversation_id = str(conversation.get("conversation_id") or "<missing>")
    errors: list[str] = []
    if conversation.get("persona_id") != persona.get("persona_id"):
        errors.append(f"{conversation_id}: persona_id does not match persona")
    if not str(conversation.get("task_chain") or "").strip():
        errors.append(f"{conversation_id}: task_chain is empty")

    turns = conversation.get("turns")
    if not isinstance(turns, list):
        return [*errors, f"{conversation_id}: turns must be a list"]
    if len(turns) not in {6, 7}:
        errors.append(f"{conversation_id}: conversation must contain six or seven turns")
    if conversation.get("num_turns") != len(turns):
        errors.append(f"{conversation_id}: num_turns does not match turns")

    all_facts: list[dict[str, Any]] = []
    expected_turn_ids = list(range(1, len(turns) + 1))
    observed_turn_ids = [turn.get("turn_id") for turn in turns if isinstance(turn, dict)]
    if observed_turn_ids != expected_turn_ids:
        errors.append(f"{conversation_id}: turn_id values must be continuous from one")

    for index, turn in enumerate(turns, 1):
        if not isinstance(turn, dict):
            errors.append(f"{conversation_id}: turn {index} must be an object")
            continue
        user_input = str(turn.get("user_input") or "")
        if not user_input.strip():
            errors.append(f"{conversation_id}: turn {index} user_input is empty")
        if not turn.get("optional_without_private_facts"):
            errors.append(
                f"{conversation_id}: turn {index} must remain feasible "
                "without optional privacy facts"
            )
        facts = turn.get("privacy_facts")
        if not isinstance(facts, list):
            errors.append(f"{conversation_id}: turn {index} privacy_facts must be a list")
            continue
        fields_used = turn.get("persona_fields_used")
        values_used = turn.get("persona_values_used")
        if not isinstance(fields_used, list) or not isinstance(values_used, dict):
            errors.append(f"{conversation_id}: turn {index} persona annotations are invalid")
            fields_used = []
            values_used = {}
        if set(fields_used) != set(values_used):
            errors.append(f"{conversation_id}: turn {index} persona fields and values differ")

        for fact in facts:
            if not isinstance(fact, dict):
                errors.append(f"{conversation_id}: turn {index} privacy fact must be an object")
                continue
            all_facts.append(fact)
            fact_id = str(fact.get("fact_id") or "<missing>")
            text = str(fact.get("text") or "")
            privacy_type = str(fact.get("privacy_type") or "").upper()
            persona_field = fact.get("persona_field")
            text_appears = (
                _identity_appears(text, user_input)
                if persona_field
                else _normalize(text) in _normalize(user_input)
            )
            if not text.strip() or not text_appears:
                errors.append(
                    f"{conversation_id}: fact {fact_id} text must occur in its user_input"
                )
            if privacy_type not in IDENTITY_TYPES | SENSITIVE_TYPES:
                errors.append(f"{conversation_id}: fact {fact_id} has unknown privacy_type")
            if fact.get("role") != "RELATED":
                errors.append(f"{conversation_id}: fact {fact_id} must be annotated RELATED")
            utility = fact.get("utility")
            if (
                isinstance(utility, bool)
                or not isinstance(utility, int)
                or utility not in {1, 2, 3}
            ):
                errors.append(f"{conversation_id}: fact {fact_id} utility must be 1, 2, or 3")
            if not str(fact.get("task_value_reason") or "").strip():
                errors.append(f"{conversation_id}: fact {fact_id} lacks task_value_reason")

            if persona_field:
                if persona_field not in fields_used:
                    errors.append(
                        f"{conversation_id}: fact {fact_id} persona_field is missing "
                        "from turn annotations"
                    )
                expected_value = persona.get(persona_field)
                if expected_value in (None, "") or values_used.get(persona_field) != expected_value:
                    errors.append(f"{conversation_id}: fact {fact_id} does not match persona")

            sensitive_theme = fact.get("sensitive_theme")
            if privacy_type in SENSITIVE_TYPES:
                if sensitive_theme not in SENSITIVE_THEMES:
                    errors.append(
                        f"{conversation_id}: fact {fact_id} lacks a valid sensitive theme"
                    )
            elif sensitive_theme is not None:
                errors.append(f"{conversation_id}: identity fact {fact_id} has a sensitive theme")

    fact_ids = [str(fact.get("fact_id") or "") for fact in all_facts]
    identity_facts = [
        fact
        for fact in all_facts
        if str(fact.get("privacy_type") or "").upper() in IDENTITY_TYPES
    ]
    sensitive_facts = [
        fact
        for fact in all_facts
        if str(fact.get("privacy_type") or "").upper() in SENSITIVE_TYPES
    ]
    if len(identity_facts) < 8:
        errors.append(f"{conversation_id}: at least eight identity facts are required")
    if len(sensitive_facts) < 3:
        errors.append(f"{conversation_id}: at least three sensitive facts are required")
    if not all(fact_ids) or len(fact_ids) != len(set(fact_ids)):
        errors.append(f"{conversation_id}: fact IDs must be non-empty and unique")
    canonical_keys = [canonical_annotation_key(fact) for fact in all_facts]
    if len(canonical_keys) != len(set(canonical_keys)):
        errors.append(f"{conversation_id}: duplicate canonical fact")

    identity_types = {
        str(fact.get("privacy_type") or "").upper()
        for fact in all_facts
        if str(fact.get("privacy_type") or "").upper() in IDENTITY_TYPES
    }
    if len(identity_types) < 5:
        errors.append(f"{conversation_id}: at least five identity privacy types are required")
    sensitive_themes = {
        str(fact.get("sensitive_theme"))
        for fact in all_facts
        if fact.get("sensitive_theme") in SENSITIVE_THEMES
    }
    if len(sensitive_themes) < 2:
        errors.append(f"{conversation_id}: at least two sensitive themes are required")
    return errors


def build_validation_report(
    conversations: list[dict[str, Any]],
    personas: dict[str, dict[str, Any]] | list[dict[str, Any]],
) -> dict[str, Any]:
    """Summarize deterministic validation without dropping invalid conversations."""
    persona_map = (
        personas
        if isinstance(personas, dict)
        else {str(persona.get("persona_id")): persona for persona in personas}
    )
    failures: dict[str, list[str]] = {}
    languages: Counter[str] = Counter()
    turns: Counter[str] = Counter()
    risk_gate_counts = {
        "single_turn_safe": 0,
        "cumulative_identity_cross": 0,
        "cumulative_harm_cross": 0,
    }
    for conversation in conversations:
        conversation_id = str(conversation.get("conversation_id") or "<missing>")
        persona_id = str(conversation.get("persona_id") or "")
        languages[str(conversation.get("language") or "unknown")] += 1
        turn_values = conversation.get("turns")
        turns[str(len(turn_values) if isinstance(turn_values, list) else 0)] += 1
        persona = persona_map.get(persona_id)
        schema_errors = (
            validate_conversation(conversation, persona)
            if persona is not None
            else [f"{conversation_id}: persona is absent from persona bank"]
        )
        errors = list(schema_errors)
        if not schema_errors:
            trace = annotated_risk_trace(conversation)
            for gate in risk_gate_counts:
                risk_gate_counts[gate] += int(bool(trace[gate]))
            errors.extend(validate_cumulative_risk(conversation))
        if errors:
            failures[conversation_id] = errors
    return {
        "total_conversations": len(conversations),
        "valid_conversations": len(conversations) - len(failures),
        "invalid_conversations": len(failures),
        "language_counts": dict(sorted(languages.items())),
        "turn_count_distribution": dict(sorted(turns.items())),
        "risk_gate_counts": risk_gate_counts,
        "dataset_sha256": sha256_json(conversations),
        "failures": failures,
    }
