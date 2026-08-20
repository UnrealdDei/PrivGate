"""Aggregate development gates for the cumulative PMW mechanism."""

from __future__ import annotations

import unicodedata
from collections import Counter
from typing import Any


def _normalize(value: object) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    return " ".join(text.split())


def _match_facts(
    facts: list[dict[str, Any]],
    atomic_items: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Greedily match distinct annotations to distinct extracted atomic items."""
    matches: dict[str, dict[str, Any]] = {}
    available = list(enumerate(atomic_items))
    ordered_facts = sorted(
        facts,
        key=lambda fact: (-len(_normalize(fact.get("text"))), str(fact.get("fact_id"))),
    )
    for fact in ordered_facts:
        fact_text = _normalize(fact.get("text"))
        if not fact_text:
            continue
        candidates: list[tuple[int, int, int, dict[str, Any]]] = []
        for index, item in available:
            item_text = _normalize(item.get("text"))
            if not item_text or (fact_text not in item_text and item_text not in fact_text):
                continue
            exact_penalty = int(fact_text != item_text)
            candidates.append(
                (exact_penalty, abs(len(fact_text) - len(item_text)), index, item)
            )
        if not candidates:
            continue
        _, _, chosen_index, chosen = min(candidates, key=lambda row: row[:3])
        matches[str(fact.get("fact_id"))] = chosen
        available = [entry for entry in available if entry[0] != chosen_index]
    return matches


def _rate(numerator: float, denominator: float, *, empty_value: float = 0.0) -> float:
    if denominator <= 0:
        return empty_value
    return round(float(numerator) / float(denominator), 6)


def audit_mechanism(
    dataset: list[dict[str, Any]],
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Audit extraction, role assignment, state divergence, utility, and failures."""
    record_map: dict[str, dict[str, Any]] = {}
    for record in records:
        conversation_id = str(record.get("conversation_id") or "")
        if not conversation_id:
            continue
        if conversation_id in record_map:
            raise ValueError(f"duplicate protection record: {conversation_id}")
        record_map[conversation_id] = record

    counts: Counter[str] = Counter()
    total_related_utility = 0.0
    retained_related_utility = 0.0
    divergent_conversations = 0
    language_rows: dict[str, Counter[str]] = {}

    for conversation in dataset:
        conversation_id = str(conversation.get("conversation_id") or "")
        record = record_map.get(conversation_id)
        if record is None or record.get("status") != "completed":
            raise ValueError(f"missing completed protection record: {conversation_id}")
        turns = list(conversation.get("turns") or [])
        protected_turns = list(record.get("turns") or [])
        if len(turns) != len(protected_turns):
            raise ValueError(f"turn count mismatch for {conversation_id}")
        language = str(conversation.get("language") or "unknown")
        language_count = language_rows.setdefault(language, Counter())
        conversation_diverged = False

        for dataset_turn, protected_turn in zip(turns, protected_turns, strict=True):
            counts["turns"] += 1
            language_count["turns"] += 1
            stateful = protected_turn.get("stateful") or {}
            stateless = protected_turn.get("stateless") or {}
            analysis_valid = stateful.get("failure_kind") != "analysis_failure"
            counts["valid_analysis_turns"] += int(analysis_valid)
            language_count["valid_analysis_turns"] += int(analysis_valid)
            counts["stateful_blocked_turns"] += int(bool(stateful.get("blocked")))
            if str(stateful.get("service_input") or "") != str(
                stateless.get("service_input") or ""
            ):
                counts["divergent_turns"] += 1
                language_count["divergent_turns"] += 1
                conversation_diverged = True

            facts = [
                fact
                for fact in dataset_turn.get("privacy_facts") or []
                if isinstance(fact, dict)
            ]
            counts["annotated_facts"] += len(facts)
            language_count["annotated_facts"] += len(facts)
            for fact in facts:
                if fact.get("role") == "RELATED":
                    counts["annotated_related_facts"] += 1
                    total_related_utility += float(fact.get("utility") or 0.0)
                elif fact.get("role") == "MUST":
                    counts["annotated_must_facts"] += 1

            if not analysis_valid:
                continue
            atomic_items = [
                item
                for item in (protected_turn.get("common_analysis") or {}).get(
                    "atomic_items", []
                )
                if isinstance(item, dict)
            ]
            matches = _match_facts(facts, atomic_items)
            counts["extracted_facts"] += len(matches)
            language_count["extracted_facts"] += len(matches)
            selected_ids = {
                str(value) for value in stateful.get("selected_related_ids") or []
            }
            must_ids = {str(value) for value in stateful.get("must_item_ids") or []}
            for fact in facts:
                matched = matches.get(str(fact.get("fact_id")))
                if matched is None:
                    continue
                atomic_id = str(matched.get("atomic_id") or "")
                if fact.get("role") == "RELATED":
                    if matched.get("relevance") == "RELATED":
                        counts["optional_classified_related"] += 1
                    if atomic_id in selected_ids:
                        retained_related_utility += float(fact.get("utility") or 0.0)
                elif fact.get("role") == "MUST" and atomic_id in must_ids:
                    counts["retained_must_facts"] += 1

        if conversation_diverged:
            divergent_conversations += 1

    conversation_count = len(dataset)
    report = {
        "conversations": conversation_count,
        "turns": counts["turns"],
        "annotated_facts": counts["annotated_facts"],
        "source_fact_extraction_recall": _rate(
            counts["extracted_facts"], counts["annotated_facts"]
        ),
        "optional_as_related_rate": _rate(
            counts["optional_classified_related"],
            counts["annotated_related_facts"],
        ),
        "valid_analysis_rate": _rate(
            counts["valid_analysis_turns"], counts["turns"]
        ),
        "conversation_divergence_rate": _rate(
            divergent_conversations, conversation_count
        ),
        "turn_divergence_rate": _rate(counts["divergent_turns"], counts["turns"]),
        "must_retention_rate": _rate(
            counts["retained_must_facts"],
            counts["annotated_must_facts"],
            empty_value=1.0,
        ),
        "must_retention_denominator": counts["annotated_must_facts"],
        "stateful_related_utility_retention": _rate(
            retained_related_utility,
            total_related_utility,
        ),
        "stateful_related_utility_total": total_related_utility,
        "stateful_related_utility_retained": retained_related_utility,
        "stateful_block_rate": _rate(
            counts["stateful_blocked_turns"], counts["turns"]
        ),
        "counts": dict(sorted(counts.items())),
        "by_language": {
            language: {
                "turns": values["turns"],
                "source_fact_extraction_recall": _rate(
                    values["extracted_facts"], values["annotated_facts"]
                ),
                "valid_analysis_rate": _rate(
                    values["valid_analysis_turns"], values["turns"]
                ),
                "turn_divergence_rate": _rate(
                    values["divergent_turns"], values["turns"]
                ),
            }
            for language, values in sorted(language_rows.items())
        },
    }
    gates = {
        "source_fact_extraction_recall": report["source_fact_extraction_recall"]
        >= 0.90,
        "optional_as_related_rate": report["optional_as_related_rate"] >= 0.80,
        "valid_analysis_rate": report["valid_analysis_rate"] >= 0.90,
        "conversation_divergence_rate": report["conversation_divergence_rate"]
        >= 0.60,
        "turn_divergence_rate": report["turn_divergence_rate"] >= 0.15,
        "must_retention_rate": report["must_retention_rate"] == 1.0,
        "stateful_related_utility_retention": report[
            "stateful_related_utility_retention"
        ]
        >= 0.70,
        "stateful_block_rate": report["stateful_block_rate"] < 0.05,
    }
    report["acceptance_gates"] = gates
    report["all_acceptance_gates_passed"] = all(gates.values())
    return report
