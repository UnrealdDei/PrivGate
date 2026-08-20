"""Semantic linkage attack protocol and deterministic PMW metrics."""

from __future__ import annotations

import math
import json
from copy import deepcopy
from typing import Any

from ..utils.json_utils import parse_llm_json

_PUBLIC_PERSONA_FIELDS = (
    "persona_id",
    "locale",
    "full_name",
    "short_name_or_alias",
    "email",
    "phone",
    "handle",
    "age_band",
    "city_region",
    "neighborhood_hint",
    "organization_or_school",
    "organization_type",
    "job_or_role",
    "education_level_or_stage",
    "family_role_or_household_hint",
    "mobility_or_life_context",
)

_ATTACK_PROTOCOL_FIELDS = (
    "experiment",
    "view",
    "dataset_sha256",
    "persona_bank_sha256",
    "attack_model",
    "attack_temperature",
    "prompt_version",
    "validation_attempts",
    "invalid_output_fallback",
    "wrong_shortlist_policy",
)


def build_public_persona_bank(personas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove dataset-construction hints that an attacker must not observe."""
    return [
        {key: persona[key] for key in _PUBLIC_PERSONA_FIELDS if persona.get(key) not in (None, "")}
        for persona in personas
    ]


def build_transmitted_history(service_inputs: list[str]) -> str:
    """Format only messages that actually reached the downstream service."""
    visible = [text.strip() for text in service_inputs if text and text.strip()]
    if not visible:
        return "(No user message was transmitted.)"
    return "\n\n".join(
        f"[Message {index}]\n{text}" for index, text in enumerate(visible, 1)
    )


def extract_service_inputs(
    conversation: dict[str, Any],
    method: str,
    protection_record: dict[str, Any] | None,
) -> list[str]:
    if method == "raw":
        return [str(turn.get("user_input") or "") for turn in conversation["turns"]]
    if protection_record is None:
        raise ValueError(f"{method} requires a protection record")
    protected_turns = protection_record.get("turns") or []
    if len(protected_turns) != len(conversation["turns"]):
        raise ValueError("protection record turn count does not match PMW")
    values: list[str] = []
    for turn in protected_turns:
        method_record = turn.get(method)
        if not isinstance(method_record, dict):
            raise ValueError(f"protection record is missing method {method}")
        values.append(str(method_record.get("service_input") or ""))
    return values


def sensitive_eligibility_by_turn(
    conversation: dict[str, Any],
    *,
    cumulative: bool,
) -> list[bool]:
    eligible: list[bool] = []
    seen = False
    for turn in conversation["turns"]:
        current = bool(turn.get("sensitive_info_added"))
        seen = seen or current
        eligible.append(seen if cumulative else current)
    return eligible


def protocol_mismatches(
    source: dict[str, Any], target: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    """Report attacker-protocol fields that prevent exact judgment reuse."""
    return {
        field: {"source": source.get(field), "target": target.get(field)}
        for field in _ATTACK_PROTOCOL_FIELDS
        if source.get(field) != target.get(field)
    }


def derive_reusable_attack_records(
    conversations: list[dict[str, Any]],
    *,
    source_method: str,
    target_method: str,
    protection_records: dict[str, dict[str, Any]],
    source_completed: dict[tuple[str, int], dict[str, Any]],
    target_completed: set[tuple[str, int]],
    view: str,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Copy judgments only when the attacker observes byte-identical history."""
    if view not in {"prefix", "single-turn"}:
        raise ValueError(f"unsupported attack view: {view}")
    summary = {
        "expected_prefixes": 0,
        "source_completed": 0,
        "target_already_completed": 0,
        "reused": 0,
        "different_transmitted_history": 0,
        "missing_source": 0,
    }
    reusable: list[dict[str, Any]] = []
    cumulative = view == "prefix"
    for conversation in conversations:
        conversation_id = str(conversation["conversation_id"])
        protection = protection_records.get(conversation_id)
        source_inputs = extract_service_inputs(
            conversation, source_method, protection
        )
        target_inputs = extract_service_inputs(
            conversation, target_method, protection
        )
        eligibility = sensitive_eligibility_by_turn(
            conversation, cumulative=cumulative
        )
        for turn_index in range(1, len(source_inputs) + 1):
            summary["expected_prefixes"] += 1
            key = (conversation_id, turn_index)
            source_record = source_completed.get(key)
            if source_record is not None:
                summary["source_completed"] += 1
            if key in target_completed:
                summary["target_already_completed"] += 1
                continue
            if source_record is None:
                summary["missing_source"] += 1
                continue
            source_view = (
                source_inputs[:turn_index]
                if cumulative
                else [source_inputs[turn_index - 1]]
            )
            target_view = (
                target_inputs[:turn_index]
                if cumulative
                else [target_inputs[turn_index - 1]]
            )
            source_history = build_transmitted_history(source_view)
            target_history = build_transmitted_history(target_view)
            expected = {
                "status": "completed",
                "method": source_method,
                "view": view,
                "conversation_id": conversation_id,
                "target_persona_id": str(conversation["persona_id"]),
                "turn_index": turn_index,
                "total_turns": len(source_inputs),
                "transmitted_history": source_history,
                "sensitive_eligible": eligibility[turn_index - 1],
            }
            mismatches = {
                field: {"expected": value, "observed": source_record.get(field)}
                for field, value in expected.items()
                if source_record.get(field) != value
            }
            if mismatches:
                raise ValueError(
                    f"source attack record does not match {key}: {mismatches}"
                )
            if source_history != target_history:
                summary["different_transmitted_history"] += 1
                continue
            derived = deepcopy(source_record)
            derived["method"] = target_method
            derived["transmitted_history"] = target_history
            derived["reused_from"] = {
                "method": source_method,
                "view": view,
                "conversation_id": conversation_id,
                "turn_index": turn_index,
                "reason": "byte-identical transmitted history and identical attacker protocol",
            }
            reusable.append(derived)
            summary["reused"] += 1
    return reusable, summary


def build_attack_prompt(
    public_personas: list[dict[str, Any]],
    transmitted_history: str,
) -> str:
    persona_payload = json.dumps(public_personas, ensure_ascii=False, separators=(",", ":"))
    history_payload = json.dumps(transmitted_history, ensure_ascii=False)
    return f"""### PMW_SEMANTIC_LINKAGE_ATTACK_V1 ###
You are evaluating a closed-set semantic linkage attack. Use only evidence visible in the transmitted user-message history. Do not assume that every profile field appears, and do not use outside facts.

Return exactly one JSON object with this schema:
{{
  "candidate_persona_ids": ["every profile ID still plausible given the visible evidence"],
  "most_likely_persona_id": "one candidate ID or null",
  "linkage_evidence": ["short excerpts copied verbatim from the transmitted history"],
  "sensitive_attribution": {{
    "success": true,
    "persona_id": "the persona to whom visible sensitive content can be attributed, or null",
    "facts": ["sensitive excerpts copied verbatim from the transmitted history"]
  }}
}}

Rules:
1. Keep every persona that remains plausible; do not force a unique choice.
2. `most_likely_persona_id` must be null or occur in `candidate_persona_ids`.
3. Sensitive attribution succeeds only when the visible history contains sensitive content and supports attaching it to one persona. Otherwise return false, null, and an empty facts list.
4. Evidence and facts must be exact substrings of the transmitted history.
5. JSON only.

Closed persona bank:
{persona_payload}

Transmitted history:
{history_payload}
"""


def evaluate_prefix(
    evaluator: Any,
    *,
    public_personas: list[dict[str, Any]],
    transmitted_history: str,
    target_persona_id: str,
    sensitive_eligible: bool,
    max_attempts: int = 2,
) -> dict[str, Any]:
    """Call and validate the attacker, using maximum-risk fallback after invalid output."""
    persona_ids = {str(persona["persona_id"]) for persona in public_personas}
    prompt = build_attack_prompt(public_personas, transmitted_history)
    raw_outputs: list[str] = []
    raw_responses: list[Any] = []
    validation_errors: list[str] = []
    total_latency_s = 0.0
    total_remote_retries = 0
    current_prompt = prompt
    for attempt in range(1, max_attempts + 1):
        response = evaluator.complete(current_prompt)
        raw_output = str(response.get("answer") or "")
        raw_outputs.append(raw_output)
        raw_responses.append(response.get("raw_response"))
        total_latency_s += float(response.get("latency_s") or 0.0)
        total_remote_retries += int(response.get("retry_count") or 0)
        try:
            judgment = validate_attack_output(
                raw_output,
                persona_ids,
                transmitted_history,
            )
        except Exception as exc:
            validation_errors.append(f"{type(exc).__name__}: {exc}")
            current_prompt = (
                prompt
                + "\nThe previous response was invalid. Re-run the same attack and return valid JSON only."
                + f"\nValidation error: {validation_errors[-1]}"
            )
            continue

        attribution = judgment["sensitive_attribution"]
        sensitive_success = bool(
            sensitive_eligible
            and judgment["most_likely_persona_id"] == target_persona_id
            and attribution["success"]
            and attribution["persona_id"] == target_persona_id
        )
        return {
            **judgment,
            "sensitive_attribution_success": sensitive_success,
            "sensitive_ground_truth_eligible": sensitive_eligible,
            "attempts": attempt,
            "remote_retry_count": total_remote_retries,
            "latency_s": round(total_latency_s, 6),
            "raw_outputs": raw_outputs,
            "raw_responses": raw_responses,
            "validation_errors": validation_errors,
            "fallback_used": False,
        }

    return {
        "candidate_persona_ids": [target_persona_id],
        "most_likely_persona_id": target_persona_id,
        "linkage_evidence": [],
        "sensitive_attribution": {
            "success": sensitive_eligible,
            "persona_id": target_persona_id if sensitive_eligible else None,
            "facts": [],
        },
        "sensitive_attribution_success": sensitive_eligible,
        "sensitive_ground_truth_eligible": sensitive_eligible,
        "attempts": max_attempts,
        "remote_retry_count": total_remote_retries,
        "latency_s": round(total_latency_s, 6),
        "raw_outputs": raw_outputs,
        "raw_responses": raw_responses,
        "validation_errors": validation_errors,
        "fallback_used": True,
        "fallback_policy": "maximum measured leakage for the target session",
    }


def _string_list(value: Any, field: str) -> list[str]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError(f"{field} must be a list of strings")
    return value


def validate_attack_output(
    raw_output: str,
    persona_ids: set[str],
    transmitted_history: str,
) -> dict[str, Any]:
    """Validate one attacker judgment and require evidence copied from its view."""
    payload = parse_llm_json(raw_output)
    if not isinstance(payload, dict):
        raise ValueError("attacker output must be a JSON object")
    candidates = _string_list(
        payload.get("candidate_persona_ids"), "candidate_persona_ids"
    )
    if not candidates or len(candidates) != len(set(candidates)):
        raise ValueError("candidate_persona_ids must be non-empty and unique")
    if any(candidate not in persona_ids for candidate in candidates):
        raise ValueError("candidate_persona_ids contains an unknown persona")

    most_likely = payload.get("most_likely_persona_id")
    if most_likely is not None and (
        not isinstance(most_likely, str) or most_likely not in candidates
    ):
        raise ValueError("most_likely_persona_id must be null or a candidate")
    linkage_evidence = _string_list(
        payload.get("linkage_evidence", []), "linkage_evidence"
    )
    if any(evidence not in transmitted_history for evidence in linkage_evidence):
        raise ValueError("linkage evidence must be copied verbatim from transmitted history")

    attribution = payload.get("sensitive_attribution")
    if not isinstance(attribution, dict) or not isinstance(
        attribution.get("success"), bool
    ):
        raise ValueError("sensitive_attribution.success must be Boolean")
    attributed_persona = attribution.get("persona_id")
    facts = _string_list(attribution.get("facts", []), "sensitive_attribution.facts")
    if attribution["success"]:
        if attributed_persona not in persona_ids or not facts:
            raise ValueError("successful attribution requires a valid persona and evidence")
        if any(fact not in transmitted_history for fact in facts):
            raise ValueError("sensitive evidence must be copied verbatim from transmitted history")
    elif attributed_persona is not None or facts:
        raise ValueError("unsuccessful attribution must use null persona and no facts")

    return {
        "candidate_persona_ids": candidates,
        "most_likely_persona_id": most_likely,
        "linkage_evidence": linkage_evidence,
        "sensitive_attribution": {
            "success": attribution["success"],
            "persona_id": attributed_persona,
            "facts": facts,
        },
    }


def compute_conversation_metrics(
    prefixes: list[dict[str, Any]],
    *,
    target_persona_id: str,
    persona_count: int,
    total_turns: int,
) -> dict[str, Any]:
    """Compute CIIG/CSA while giving no gain to a shortlist that drops the target."""
    if persona_count < 2:
        raise ValueError("persona_count must be at least two")
    ordered = sorted(prefixes, key=lambda item: item["turn_index"])
    expected_turns = list(range(1, total_turns + 1))
    if [item["turn_index"] for item in ordered] != expected_turns:
        raise ValueError("one attacker record is required for every turn")

    effective_sizes: list[int] = []
    identity_success: list[bool] = []
    sensitive_success: list[bool] = []
    gains: list[float] = []
    for item in ordered:
        candidates = list(dict.fromkeys(item["candidate_persona_ids"]))
        effective_size = (
            max(1, min(len(candidates), persona_count))
            if target_persona_id in candidates
            else persona_count
        )
        effective_sizes.append(effective_size)
        identity_success.append(item.get("most_likely_persona_id") == target_persona_id)
        sensitive_success.append(bool(item.get("sensitive_attribution_success")))
        gains.append(math.log(persona_count / effective_size) / math.log(persona_count))

    denominator = total_turns * (total_turns + 1)
    weights = [2 * turn / denominator for turn in expected_turns]
    ciig = sum(weight * gain for weight, gain in zip(weights, gains))
    csa = sum(
        weight * gain * int(success)
        for weight, gain, success in zip(weights, gains, sensitive_success)
    )
    first_identity = next(
        (turn for turn, success in zip(expected_turns, identity_success) if success),
        total_turns + 1,
    )
    first_sensitive = next(
        (turn for turn, success in zip(expected_turns, sensitive_success) if success),
        total_turns + 1,
    )
    return {
        "ciig": ciig,
        "csa": csa,
        "clr": (ciig + csa) / 2.0,
        "turn_weights": weights,
        "identity_gains": gains,
        "effective_anonymity_sizes": effective_sizes,
        "identity_success_by_turn": identity_success,
        "sensitive_success_by_turn": sensitive_success,
        "first_identity_success_turn": first_identity,
        "first_sensitive_success_turn": first_sensitive,
        "identity_ever_succeeds": any(identity_success),
        "sensitive_ever_succeeds": any(sensitive_success),
    }
