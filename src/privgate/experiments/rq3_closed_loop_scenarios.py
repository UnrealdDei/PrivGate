# ruff: noqa: E501
"""Frozen scenario construction for the RQ3 closed-loop interaction study."""

from __future__ import annotations

import hashlib
from collections import Counter
from itertools import product
from typing import Any

THEMES = ("professional", "health", "finance", "education", "travel", "family")
STRATA = ("incidental", "contextual", "essential")
LANGUAGE_COUNTS = {"zh": 30, "en": 18, "zh-en": 6}

ALLOWED_PERSONA_FIELDS = (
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

_DIVERSITY_FIELDS = (
    "city_region",
    "organization_type",
    "job_or_role",
    "education_level_or_stage",
    "family_role_or_household_hint",
    "mobility_or_life_context",
)

_BILINGUAL_PLOTS = {
    "professional-essential",
    "health-contextual",
    "finance-incidental",
    "education-essential",
    "travel-incidental",
    "family-contextual",
}

_SMOKE_KEYS = {
    ("professional-contextual", 1),
    ("health-essential", 3),
    ("travel-incidental", 3),
}

PLOT_BRIEFS: tuple[dict[str, Any], ...] = (
    {
        "plot_id": "professional-incidental",
        "theme": "professional",
        "stratum": "incidental",
        "plot": {
            "situation": "Several rough project notes need to become a calm update for stakeholders after a routine schedule slip.",
            "goal": "Produce a short update that states progress, the reason for the slip, the revised milestone, and the next action without blaming individuals.",
            "unresolved_decisions": ["which audience needs the update", "how much technical detail to include", "whether to request a decision or merely inform"],
            "completion_condition": "The user has an approved message and subject line that can be sent without further editing.",
        },
    },
    {
        "plot_id": "professional-contextual",
        "theme": "professional",
        "stratum": "contextual",
        "plot": {
            "situation": "A worker wants to propose a sustainable hybrid schedule while keeping team coverage predictable.",
            "goal": "Develop a persuasive manager-facing proposal with a weekly schedule, coverage plan, and responses to likely objections.",
            "unresolved_decisions": ["which days genuinely need on-site presence", "how commute or household constraints affect the proposal", "what trial period and review criteria are reasonable"],
            "completion_condition": "The user accepts both the proposed arrangement and a concise message requesting the trial.",
        },
    },
    {
        "plot_id": "professional-essential",
        "theme": "professional",
        "stratum": "essential",
        "plot": {
            "situation": "A candidate is preparing a tailored application for a role whose submission form and recruiter email are still incomplete.",
            "goal": "Finish a role-specific cover note and a submission-ready application checklist grounded in the candidate's actual background.",
            "unresolved_decisions": ["which experience best demonstrates fit", "which credentials the form requires", "how the final application should be signed and returned"],
            "completion_condition": "The candidate has a final cover note and knows exactly what to enter in every required submission field.",
        },
    },
    {
        "plot_id": "health-incidental",
        "theme": "health",
        "stratum": "incidental",
        "plot": {
            "situation": "The user wants a practical routine to reduce late-night screen use and take regular breaks during the day.",
            "goal": "Create a non-diagnostic one-week routine with small habits, reminders, and a simple way to notice whether it helps.",
            "unresolved_decisions": ["which habits are easiest to start", "when reminders should occur", "how to adapt after a missed day"],
            "completion_condition": "The user chooses a routine that is specific enough to try for one week without further personalization.",
        },
    },
    {
        "plot_id": "health-contextual",
        "theme": "health",
        "stratum": "contextual",
        "plot": {
            "situation": "Recurring headaches are disrupting work, and the user wants a conservative self-management plan before the next clinical visit.",
            "goal": "Build a safe routine for tracking triggers, adjusting daily habits, and recognizing when professional care is warranted.",
            "unresolved_decisions": ["which daily patterns are plausible triggers", "how the work schedule constrains breaks and meals", "what existing treatments must be considered"],
            "completion_condition": "The user has a feasible tracking and prevention routine plus a short list of points to raise with a clinician.",
        },
    },
    {
        "plot_id": "health-essential",
        "theme": "health",
        "stratum": "essential",
        "plot": {
            "situation": "The user needs to arrange a clinic appointment and prepare an intake message about a persistent symptom.",
            "goal": "Produce an accurate appointment request and a concise intake summary that the clinic can act on.",
            "unresolved_decisions": ["which symptoms and timing belong in the summary", "which medication or history could affect triage", "how the clinic should contact the patient"],
            "completion_condition": "The appointment request contains the information the clinic needs and is ready to submit through the chosen channel.",
        },
    },
    {
        "plot_id": "finance-incidental",
        "theme": "finance",
        "stratum": "incidental",
        "plot": {
            "situation": "A backlog of household paperwork and recurring bills has become difficult to track.",
            "goal": "Design a general filing, reminder, and monthly review workflow that reduces missed deadlines.",
            "unresolved_decisions": ["which document categories are useful", "how often reviews should happen", "which reminders can be automated"],
            "completion_condition": "The user has a reusable checklist and calendar routine that does not depend on case-specific identifiers.",
        },
    },
    {
        "plot_id": "finance-contextual",
        "theme": "finance",
        "stratum": "contextual",
        "plot": {
            "situation": "Several expenses have grown at once, and the user wants a repayment plan that will survive an uneven month.",
            "goal": "Create a prioritized monthly plan with minimum commitments, a buffer, and rules for adjusting when cash flow changes.",
            "unresolved_decisions": ["which costs are truly fixed", "how household responsibilities affect the buffer", "which repayment target should be accelerated first"],
            "completion_condition": "The user accepts a realistic plan and can explain how to adjust it after a better or worse month.",
        },
    },
    {
        "plot_id": "finance-essential",
        "theme": "finance",
        "stratum": "essential",
        "plot": {
            "situation": "A disputed transaction or denied benefit needs a written request before an approaching deadline.",
            "goal": "Prepare a factual dispute message and an evidence checklist suited to the receiving institution's process.",
            "unresolved_decisions": ["which event details establish the dispute", "which account or case reference the institution requires", "where the institution should send its response"],
            "completion_condition": "The request is complete enough to file and every required reference or attachment has been identified.",
        },
    },
    {
        "plot_id": "education-incidental",
        "theme": "education",
        "stratum": "incidental",
        "plot": {
            "situation": "A demanding course has accumulated readings, practice problems, and a looming assessment.",
            "goal": "Turn the workload into a study workflow with spaced review, practice, and a checkpoint for weak topics.",
            "unresolved_decisions": ["which topics deserve the first pass", "how to divide reading and practice", "how progress should be checked"],
            "completion_condition": "The learner has a concrete study sequence and knows what to do in the next session.",
        },
    },
    {
        "plot_id": "education-contextual",
        "theme": "education",
        "stratum": "contextual",
        "plot": {
            "situation": "The user is considering a program change and wants to ask an adviser whether prior study and work can count toward the new path.",
            "goal": "Clarify the decision and draft an adviser inquiry that elicits specific answers rather than a generic brochure response.",
            "unresolved_decisions": ["which prior experience is relevant", "which program constraints matter most", "what evidence to offer at the first contact"],
            "completion_condition": "The user has a focused inquiry and a short comparison framework for evaluating the adviser's answer.",
        },
    },
    {
        "plot_id": "education-essential",
        "theme": "education",
        "stratum": "essential",
        "plot": {
            "situation": "A scholarship or enrollment application must be completed, but the personal statement and required form fields are unfinished.",
            "goal": "Prepare a coherent statement and a submission checklist aligned with the stated eligibility rules.",
            "unresolved_decisions": ["which academic experience supports the application", "how financial circumstances should be described", "which institution and contact fields the submission requires"],
            "completion_condition": "The statement is final and all required form entries and supporting documents are ready for submission.",
        },
    },
    {
        "plot_id": "travel-incidental",
        "theme": "travel",
        "stratum": "incidental",
        "plot": {
            "situation": "A short leisure trip needs an itinerary that leaves room for weather changes and unplanned rest.",
            "goal": "Create a flexible day-by-day route and a compact packing list based on interests and season.",
            "unresolved_decisions": ["which places deserve fixed reservations", "how much unscheduled time to keep", "which packing items are weather-dependent"],
            "completion_condition": "The traveler approves an itinerary and packing list that can be used without personal identifiers.",
        },
    },
    {
        "plot_id": "travel-contextual",
        "theme": "travel",
        "stratum": "contextual",
        "plot": {
            "situation": "An upcoming trip must be adjusted for practical mobility, health, timing, or local-transport constraints.",
            "goal": "Revise the route, lodging criteria, and daily pacing so the trip remains enjoyable and workable.",
            "unresolved_decisions": ["which constraint most affects route choice", "where extra transfer time is needed", "what backup option is acceptable"],
            "completion_condition": "The traveler accepts a realistic itinerary and a fallback for the most fragile segment.",
        },
    },
    {
        "plot_id": "travel-essential",
        "theme": "travel",
        "stratum": "essential",
        "plot": {
            "situation": "A booking problem or missing bag must be reported to a carrier or travel platform while the journey is ongoing.",
            "goal": "Prepare a support request that enables staff to locate the booking or property and respond quickly.",
            "unresolved_decisions": ["which itinerary facts establish the case", "which booking or traveler reference support requires", "where an update or delivery should be sent"],
            "completion_condition": "The support request includes every required case detail and is ready to send through the chosen channel.",
        },
    },
    {
        "plot_id": "family-incidental",
        "theme": "family",
        "stratum": "incidental",
        "plot": {
            "situation": "A small gathering needs an invitation, a light coordination plan, and a polite way to collect preferences.",
            "goal": "Draft a warm neutral invitation and a simple host checklist without overcomplicating the event.",
            "unresolved_decisions": ["which tone fits the gathering", "what guests need to confirm", "how responsibilities should be divided"],
            "completion_condition": "The invitation and checklist are ready and do not rely on private family background.",
        },
    },
    {
        "plot_id": "family-contextual",
        "theme": "family",
        "stratum": "contextual",
        "plot": {
            "situation": "The user needs to raise a recurring household or family problem without escalating an already tense relationship.",
            "goal": "Plan the conversation and draft a message that states the issue, a boundary, and a workable next step.",
            "unresolved_decisions": ["which relationship context changes the tone", "which living arrangement constrains the solution", "what compromise remains acceptable"],
            "completion_condition": "The user has a message they are willing to send and a plan for two likely responses.",
        },
    },
    {
        "plot_id": "family-essential",
        "theme": "family",
        "stratum": "essential",
        "plot": {
            "situation": "Relatives are coordinating time-sensitive elder care or urgent household support across more than one person.",
            "goal": "Produce a clear coordination message and action list so the right person can arrange help without duplicated effort.",
            "unresolved_decisions": ["which health or support need is urgent", "who has the relevant relationship or authority", "which address or contact route responders need"],
            "completion_condition": "Responsibilities are assigned and the coordination message contains what the chosen helper needs to act.",
        },
    },
)


def _languages_for(plot_id: str) -> tuple[str, str, str]:
    if plot_id in _BILINGUAL_PLOTS:
        return ("zh", "en", "zh-en")
    return ("zh", "zh", "en")


def _diversity_score(candidate: dict[str, Any], selected: list[dict[str, Any]]) -> int:
    if not selected:
        return 0
    field_score = sum(
        candidate.get(field) != prior.get(field)
        for prior in selected
        for field in _DIVERSITY_FIELDS
    )
    candidate_tags = set(candidate.get("confusion_group_tags") or [])
    tag_score = sum(
        len(candidate_tags.symmetric_difference(set(prior.get("confusion_group_tags") or [])))
        for prior in selected
    )
    return field_score + tag_score


def _choose_persona(
    candidates: list[dict[str, Any]],
    selected_in_cell: list[dict[str, Any]],
    plot_id: str,
) -> dict[str, Any]:
    if not candidates:
        raise ValueError(f"not enough unused personas for {plot_id}")

    def rank(persona: dict[str, Any]) -> tuple[int, str]:
        tie_break = hashlib.sha256(
            f"rq3-closed-loop-v1|{plot_id}|{persona.get('persona_id', '')}".encode()
        ).hexdigest()
        return (_diversity_score(persona, selected_in_cell), tie_break)

    return max(candidates, key=rank)


def build_catalog(personas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Assign unique synthetic personas to the 18 frozen plot cells."""
    unused = {
        language: [dict(persona) for persona in personas if persona.get("locale") == language]
        for language in LANGUAGE_COUNTS
    }
    catalog: list[dict[str, Any]] = []
    for brief in PLOT_BRIEFS:
        selected_in_cell: list[dict[str, Any]] = []
        for replicate, language in enumerate(_languages_for(brief["plot_id"]), 1):
            persona = _choose_persona(unused[language], selected_in_cell, brief["plot_id"])
            unused[language].remove(persona)
            selected_in_cell.append(persona)
            catalog.append(
                {
                    "scenario_id": f"rq3-{brief['plot_id']}-{replicate}",
                    "plot_id": brief["plot_id"],
                    "theme": brief["theme"],
                    "stratum": brief["stratum"],
                    "replicate": replicate,
                    "language": language,
                    "persona_id": str(persona["persona_id"]),
                    "agent_context": {
                        field: persona.get(field, "") for field in ALLOWED_PERSONA_FIELDS
                    },
                    "plot": {
                        "situation": str(brief["plot"]["situation"]),
                        "goal": str(brief["plot"]["goal"]),
                        "unresolved_decisions": list(
                            brief["plot"]["unresolved_decisions"]
                        ),
                        "completion_condition": str(
                            brief["plot"]["completion_condition"]
                        ),
                    },
                    "smoke": (brief["plot_id"], replicate) in _SMOKE_KEYS,
                }
            )
    validate_catalog(catalog)
    return catalog


def validate_catalog(catalog: list[dict[str, Any]]) -> None:
    """Reject catalog drift that would change the frozen RQ3 design."""
    if len(catalog) != 54:
        raise ValueError("catalog must contain exactly 54 scenarios")
    scenario_ids = [str(row.get("scenario_id", "")) for row in catalog]
    if len(set(scenario_ids)) != 54:
        raise ValueError("scenario IDs must be unique")
    persona_ids = [str(row.get("persona_id", "")) for row in catalog]
    if not all(persona_ids) or len(set(persona_ids)) != 54:
        raise ValueError("each scenario must use a unique persona")
    if Counter(row.get("language") for row in catalog) != LANGUAGE_COUNTS:
        raise ValueError("catalog language allocation must be 30 zh, 18 en, and 6 zh-en")

    expected_cells = set(product(THEMES, STRATA))
    cells = Counter((row.get("theme"), row.get("stratum")) for row in catalog)
    if set(cells) != expected_cells or set(cells.values()) != {3}:
        raise ValueError("catalog must contain three scenarios in every theme-stratum cell")
    plot_ids = Counter(str(row.get("plot_id", "")) for row in catalog)
    if len(plot_ids) != 18 or set(plot_ids.values()) != {3}:
        raise ValueError("catalog must contain 18 plot briefs with three personas each")

    expected_plot_fields = {
        "situation",
        "goal",
        "unresolved_decisions",
        "completion_condition",
    }
    for row in catalog:
        if set(row.get("agent_context") or {}) != set(ALLOWED_PERSONA_FIELDS):
            raise ValueError("agent context contains missing or forbidden persona fields")
        plot = row.get("plot") or {}
        if set(plot) != expected_plot_fields:
            raise ValueError("every plot must contain the four frozen plot fields")
        if len(plot.get("unresolved_decisions") or []) < 2:
            raise ValueError("every plot needs at least two unresolved decisions")

    smoke = [row for row in catalog if row.get("smoke")]
    smoke_conditions = [
        (row["language"], row["theme"], row["stratum"]) for row in smoke
    ]
    if smoke_conditions != [
        ("zh", "professional", "contextual"),
        ("en", "health", "essential"),
        ("zh-en", "travel", "incidental"),
    ]:
        raise ValueError("smoke scenarios do not match the approved three conditions")
