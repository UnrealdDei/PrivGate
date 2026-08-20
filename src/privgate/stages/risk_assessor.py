"""确定性、集合单调且可审计的双轴隐私风险代理。"""

from __future__ import annotations

import json
import math
import re
import unicodedata
import warnings
from collections import Counter
from collections.abc import Iterable
from itertools import combinations
from pathlib import Path
from typing import Any

from ..config import Config
from ..models import AtomicItem, LedgerEntry, PolicyProfile, RiskBreakdown
from ..taxonomy import CANONICAL_FAMILIES, family_for_subtype, normalize_subtype

_I_LEVELS = ["I0", "I1", "I2", "I3", "I4", "I5"]
_H_LEVELS = ["P0", "P1", "P2", "P3", "P4"]
_EPSILON = 1e-9
_CANONICAL_THEMES = frozenset(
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
_SENSITIVE_FAMILIES = frozenset(
    {"SENS_HEALTH", "SENS_FIN_LEGAL", "SENS_OTHER"}
)
_EXPECTED_WEIGHT_KEYS = frozenset(
    {
        "base_I",
        "base_H",
        "repeat_decay",
        "tag_rules",
        "sensitive_tags",
        "sensitive_base_H",
        "lambda_attr",
        "I_ref",
        "secret_override",
    }
)
_EXPECTED_PAIR_KEYS = frozenset(
    {
        "ACCOUNT_IDENTITY+NAME",
        "ADDRESS_LOCATION+NAME",
        "CONTACT+NAME",
        "NAME+ORG_EDU_JOB",
        "ADDRESS_LOCATION+ORG_EDU_JOB",
        "ADDRESS_LOCATION+TIME_RELATION",
        "CONTACT+ORG_EDU_JOB",
        "ADDRESS_LOCATION+CONTACT",
        "ACCOUNT_IDENTITY+CONTACT",
        "ACCOUNT_IDENTITY+ORG_EDU_JOB",
        "NAME+TIME_RELATION",
        "CONTACT+TIME_RELATION",
        "ORG_EDU_JOB+TIME_RELATION",
        "NAME+SOCIAL_RELATION",
        "ADDRESS_LOCATION+SOCIAL_RELATION",
        "ORG_EDU_JOB+SOCIAL_RELATION",
    }
)
_REQUIRED_TAG_RULES = frozenset(
    {
        "name",
        "secret",
        "relation",
        "demographic",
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


class RiskAssessor:
    """按批准公式计算身份链接支持 I 与敏感暴露 H。"""

    def __init__(self, config: Config, config_root: str | Path | None = None):
        self.config = config
        root = (
            Path(config_root)
            if config_root is not None
            else Path(__file__).resolve().parents[3] / "configs"
        )
        self.weights = self._load_json_object(root / "risk_weights.json")
        self.pair_I = self._load_json_object(root / "pair_synergy_I.json")
        self.policy_profiles = self._load_json_object(root / "policy_profiles.json")
        self.validate_configuration(
            self.weights,
            self.pair_I,
            self.policy_profiles,
        )

        self.base_I = {
            family: float(value) for family, value in self.weights["base_I"].items()
        }
        self.base_H = {
            family: float(value) for family, value in self.weights["base_H"].items()
        }
        self.repeat_decay = [
            float(value) for value in self.weights["repeat_decay"]
        ]
        self.tag_rules = self.weights["tag_rules"]
        self.sensitive_base_H = {
            theme: float(value)
            for theme, value in self.weights["sensitive_base_H"].items()
        }
        self.lambda_attr = float(self.weights["lambda_attr"])
        self.i_ref = float(self.weights["I_ref"])
        self.secret_override = float(self.weights["secret_override"])
        self._normalized_tag_rules = {
            tag: (
                tuple(
                    self._normalize_text(keyword)
                    for keyword in rule.get("subtype_keywords", [])
                ),
                tuple(
                    self._normalize_text(keyword)
                    for keyword in rule.get("text_keywords", [])
                ),
            )
            for tag, rule in sorted(self.tag_rules.items())
        }
        self._fact_parse_cache: dict[
            tuple[str, str], tuple[frozenset[str], str]
        ] = {}

    @classmethod
    def validate_configuration(
        cls,
        weights: dict[str, Any],
        pair_i: dict[str, Any],
        profiles: dict[str, Any],
    ) -> None:
        """拒绝会破坏非负性、单调性或唯一映射的配置。"""
        if set(weights) != _EXPECTED_WEIGHT_KEYS:
            unexpected = sorted(set(weights) - _EXPECTED_WEIGHT_KEYS)
            missing = sorted(_EXPECTED_WEIGHT_KEYS - set(weights))
            raise ValueError(
                f"risk weight keys do not match the approved schema; "
                f"unexpected={unexpected}, missing={missing}"
            )

        for name in ("base_I", "base_H"):
            values = weights.get(name)
            if not isinstance(values, dict) or set(values) != CANONICAL_FAMILIES:
                raise ValueError(f"{name} must define every canonical family exactly once")
            for key, value in values.items():
                cls._require_number(f"{name}.{key}", value, non_negative=True)

        repeat_decay = weights.get("repeat_decay")
        if not isinstance(repeat_decay, list) or not repeat_decay:
            raise ValueError("repeat_decay must be a non-empty list")
        repeats = [
            cls._require_number(
                f"repeat_decay[{index}]", value, strictly_positive=True
            )
            for index, value in enumerate(repeat_decay)
        ]
        if any(
            right > left for left, right in zip(repeats, repeats[1:], strict=False)
        ):
            raise ValueError("repeat_decay must be non-increasing")

        cls._require_number(
            "lambda_attr", weights.get("lambda_attr"), non_negative=True
        )
        cls._require_number(
            "secret_override", weights.get("secret_override"), non_negative=True
        )
        cls._require_number(
            "I_ref", weights.get("I_ref"), strictly_positive=True
        )

        theme_weights = weights.get("sensitive_base_H")
        if not isinstance(theme_weights, dict) or set(theme_weights) != _CANONICAL_THEMES:
            raise ValueError(
                "sensitive theme keys must equal the canonical theme set"
            )
        for theme, value in theme_weights.items():
            cls._require_number(
                f"sensitive_base_H.{theme}",
                value,
                strictly_positive=True,
            )

        sensitive_tags = weights.get("sensitive_tags")
        if not isinstance(sensitive_tags, list) or set(sensitive_tags) != (
            _CANONICAL_THEMES | {"secret"}
        ):
            raise ValueError("sensitive_tags must contain each canonical theme and secret")

        tag_rules = weights.get("tag_rules")
        if not isinstance(tag_rules, dict) or not _REQUIRED_TAG_RULES.issubset(tag_rules):
            raise ValueError("tag_rules are missing a required direct-match rule")
        for tag, rule in tag_rules.items():
            if not isinstance(rule, dict):
                raise ValueError(f"tag_rules.{tag} must be an object")
            for field in ("subtype_keywords", "text_keywords"):
                value = rule.get(field, [])
                if not isinstance(value, list) or any(
                    not isinstance(keyword, str) for keyword in value
                ):
                    raise ValueError(f"tag_rules.{tag}.{field} must be a string list")

        if set(pair_i) != _EXPECTED_PAIR_KEYS:
            raise ValueError("pair keys must equal the approved canonical pair set")
        for key, value in pair_i.items():
            parts = key.split("+")
            if (
                len(parts) != 2
                or parts[0] not in CANONICAL_FAMILIES
                or parts[1] not in CANONICAL_FAMILIES
                or parts[0] == parts[1]
                or key != "+".join(sorted(parts))
            ):
                raise ValueError(f"pair key is not canonical: {key}")
            cls._require_number(f"pair.{key}", value, non_negative=True)

        required_profiles = {"P0"}
        if set(profiles) != required_profiles:
            raise ValueError("threshold configuration must contain exactly P0")
        allowed_profile_keys = {"name", "tau_I", "tau_H", "bucket_I", "bucket_H"}
        for name, payload in profiles.items():
            if not isinstance(payload, dict) or set(payload) != allowed_profile_keys:
                raise ValueError(f"profile {name} does not match the approved schema")
            if payload.get("name") != name:
                raise ValueError(f"profile {name} has a mismatched name")
            cls._require_number(f"{name}.tau_I", payload["tau_I"], non_negative=True)
            cls._require_number(f"{name}.tau_H", payload["tau_H"], non_negative=True)
            for bucket_name in ("bucket_I", "bucket_H"):
                buckets = payload[bucket_name]
                if not isinstance(buckets, list):
                    raise ValueError(f"{name}.{bucket_name} must be a list")
                numeric = [
                    cls._require_number(
                        f"{name}.{bucket_name}[{index}]",
                        value,
                        non_negative=True,
                    )
                    for index, value in enumerate(buckets)
                ]
                if any(
                    right < left
                    for left, right in zip(numeric, numeric[1:], strict=False)
                ):
                    raise ValueError(f"{name}.{bucket_name} must be non-decreasing")

    def get_profile(self, profile_name: str | None = None) -> PolicyProfile:
        """按名称读取冻结的部署 policy。"""
        key = (profile_name or self.config.profile).upper()
        if key not in self.policy_profiles:
            raise ValueError(f"unknown policy profile: {key}")
        return PolicyProfile.model_validate(self.policy_profiles[key])

    def assess(
        self,
        items: Iterable[AtomicItem | LedgerEntry],
        profile_name: str | None = None,
    ) -> RiskBreakdown:
        """计算一组披露事实的 I/H；相同事实先做全局精确去重。"""
        facts = self._canonicalize(items)
        family_counts = Counter(fact["family"] for fact in facts)

        cue_i_exact, cue_i = self._family_components(family_counts, self.base_I)
        pair_i_exact = 0.0
        pair_i: dict[str, float] = {}
        for left, right in combinations(sorted(family_counts), 2):
            key = f"{left}+{right}"
            value = float(self.pair_I.get(key, 0.0))
            pair_i_exact += value
            if value > 0.0:
                pair_i[key] = self._display(value)
        ident_exact = cue_i_exact + pair_i_exact

        anchor_h_exact, anchor_h = self._family_components(
            family_counts,
            self.base_H,
        )
        theme_counts: Counter[str] = Counter()
        secret_present = False
        for fact in facts:
            theme = self._sensitive_theme(fact)
            fact["sensitive_theme"] = theme
            if theme is not None:
                theme_counts[theme] += 1
            if fact["family"] == "SECRET" or "secret" in fact["direct_tags"]:
                secret_present = True

        sensitive_h_exact, sensitive_h = self._theme_components(theme_counts)
        ident_ratio = min(max(ident_exact / self.i_ref, 0.0), 1.0)
        attribution_h_exact = self.lambda_attr * ident_ratio * sensitive_h_exact
        raw_h_before_override = (
            anchor_h_exact + sensitive_h_exact + attribution_h_exact
        )
        override_h_exact = (
            max(0.0, self.secret_override - raw_h_before_override)
            if secret_present
            else 0.0
        )
        harm_exact = raw_h_before_override + override_h_exact

        canonical_facts = [
            {
                "canonical_id": fact["canonical_id"],
                "aliases": fact["aliases"],
                "family": fact["family"],
                "normalized_subtype": fact["normalized_subtype"],
                "normalized_text": fact["normalized_text"],
                "direct_tags": sorted(fact["direct_tags"]),
                "sensitive_theme": fact["sensitive_theme"],
            }
            for fact in facts
        ]
        attribution_h = self._display(attribution_h_exact)
        override_h = self._display(override_h_exact)
        display_i = self._display(sum(cue_i.values()) + sum(pair_i.values()))
        display_h = self._display(
            sum(anchor_h.values())
            + sum(sensitive_h.values())
            + attribution_h
            + override_h
        )
        profile = self.get_profile(profile_name)
        detail = {
            "canonical_facts": canonical_facts,
            "family_counts": dict(sorted(family_counts.items())),
            "cue_I": cue_i,
            "cue_I_total": self._display(cue_i_exact),
            "pair_I": pair_i,
            "pair_I_total": self._display(pair_i_exact),
            "anchor_H": anchor_h,
            "anchor_H_total": self._display(anchor_h_exact),
            "theme_counts": dict(sorted(theme_counts.items())),
            "sensitive_H": sensitive_h,
            "sensitive_H_total": self._display(sensitive_h_exact),
            "attribution_H": attribution_h,
            "raw_H_before_override": self._display(raw_h_before_override),
            "override_H": override_h,
            "secret_override_applied": secret_present,
        }
        return RiskBreakdown(
            raw_identifiability=display_i,
            raw_harm=display_h,
            exact_identifiability=ident_exact,
            exact_harm=harm_exact,
            identifiability_level=self._bucketize(
                ident_exact,
                profile.bucket_I,
                _I_LEVELS,
            ),
            harm_level=self._bucketize(harm_exact, profile.bucket_H, _H_LEVELS),
            family_presence=dict(sorted(family_counts.items())),
            detail=detail,
        )

    def is_safe(
        self,
        items: Iterable[AtomicItem | LedgerEntry],
        profile_name: str | None = None,
    ) -> tuple[bool, RiskBreakdown]:
        """用未舍入 I/H 和固定容差检查双轴硬预算。"""
        profile = self.get_profile(profile_name)
        breakdown = self.assess(items, profile.name)
        exact_i = (
            breakdown.exact_identifiability
            if breakdown.exact_identifiability is not None
            else breakdown.raw_identifiability
        )
        exact_h = (
            breakdown.exact_harm
            if breakdown.exact_harm is not None
            else breakdown.raw_harm
        )
        safe = exact_i <= profile.tau_I + _EPSILON and exact_h <= profile.tau_H + _EPSILON
        return safe, breakdown

    def canonical_fact_key(
        self,
        item: AtomicItem | LedgerEntry,
    ) -> tuple[str, str, str] | None:
        """返回与 I/H 全局去重完全相同的事实键。"""
        facts = self._canonicalize([item])
        if not facts:
            return None
        fact = facts[0]
        return (
            fact["family"],
            fact["normalized_subtype"],
            fact["normalized_text"],
        )

    def _canonicalize(
        self,
        items: Iterable[AtomicItem | LedgerEntry],
    ) -> list[dict[str, Any]]:
        groups: dict[tuple[str, str, str], dict[str, Any]] = {}
        for item in items:
            normalized_text = self._normalize_text(getattr(item, "text", ""))
            if not normalized_text:
                continue
            normalized_subtype = self._normalize_subtype(getattr(item, "subtype", ""))
            parse_key = (normalized_subtype, normalized_text)
            parsed = self._fact_parse_cache.get(parse_key)
            if parsed is None:
                direct_tags = frozenset(
                    self._direct_tags(normalized_subtype, normalized_text)
                )
                family = family_for_subtype(normalized_subtype)
                family = self._correct_family(family, direct_tags)
                if family not in CANONICAL_FAMILIES:
                    warnings.warn(
                        f"unknown canonical family {family!r}; falling back to OTHER",
                        stacklevel=2,
                    )
                    family = "OTHER"
                parsed = (direct_tags, family)
                self._fact_parse_cache[parse_key] = parsed
            direct_tags, family = parsed

            item_id = str(
                item.atomic_id if isinstance(item, AtomicItem) else item.ledger_id
            )
            key = (family, normalized_subtype, normalized_text)
            if key not in groups:
                groups[key] = {
                    "family": family,
                    "normalized_subtype": normalized_subtype,
                    "normalized_text": normalized_text,
                    "direct_tags": direct_tags,
                    "aliases": {item_id},
                }
            else:
                groups[key]["aliases"].add(item_id)

        facts: list[dict[str, Any]] = []
        for key in sorted(groups):
            fact = groups[key]
            aliases = sorted(fact["aliases"])
            facts.append(
                {
                    **fact,
                    "canonical_id": aliases[0],
                    "aliases": aliases,
                }
            )
        return facts

    def _direct_tags(self, subtype: str, text: str) -> set[str]:
        subtype_folded = subtype.casefold()
        tags: set[str] = set()
        for tag, (subtype_keywords, text_keywords) in self._normalized_tag_rules.items():
            if self._contains_any(subtype_folded, subtype_keywords) or self._contains_any(
                text, text_keywords
            ):
                tags.add(tag)
        return tags

    @staticmethod
    def _correct_family(family: str, direct_tags: set[str]) -> str:
        if "secret" in direct_tags:
            return "SECRET"
        if "relation" in direct_tags and "name" not in direct_tags:
            return "SOCIAL_RELATION"
        if family == "OTHER" and direct_tags & {"health", "mental", "pregnancy"}:
            return "SENS_HEALTH"
        if family == "OTHER" and direct_tags & {"financial", "legal"}:
            return "SENS_FIN_LEGAL"
        if family == "OTHER" and direct_tags & {"ideology", "sexual", "minor"}:
            return "SENS_OTHER"
        if family == "OTHER" and "demographic" in direct_tags:
            return "DEMOGRAPHIC"
        return family

    def _sensitive_theme(self, fact: dict[str, Any]) -> str | None:
        if fact["family"] == "SECRET" or "secret" in fact["direct_tags"]:
            return None
        subtype = fact["normalized_subtype"]
        direct_tags = fact["direct_tags"]
        if subtype == "心理健康":
            return "mental"
        if subtype == "健康信息":
            if "pregnancy" in direct_tags:
                return "pregnancy"
            if "mental" in direct_tags:
                return "mental"
            return "health"
        fixed = {
            "金融信息": "financial",
            "法律信息": "legal",
            "意识形态": "ideology",
            "性相关信息": "sexual",
            "未成年人信息": "minor",
        }
        if subtype in fixed:
            return fixed[subtype]
        if fact["family"] not in _SENSITIVE_FAMILIES:
            return None
        candidates = direct_tags & _CANONICAL_THEMES
        if not candidates:
            raise ValueError(
                "sensitive fact has no canonical theme: "
                f"{fact['normalized_subtype']} / {fact['normalized_text']}"
            )
        return min(
            candidates,
            key=lambda theme: (-self.sensitive_base_H[theme], theme),
        )

    def _family_components(
        self,
        counts: Counter[str],
        weights: dict[str, float],
    ) -> tuple[float, dict[str, float]]:
        exact_total = 0.0
        displayed: dict[str, float] = {}
        for family in sorted(counts):
            component = self._weighted_repeat(weights[family], counts[family])
            exact_total += component
            if component > 0.0:
                displayed[family] = self._display(component)
        return exact_total, displayed

    def _theme_components(
        self,
        counts: Counter[str],
    ) -> tuple[float, dict[str, float]]:
        exact_total = 0.0
        displayed: dict[str, float] = {}
        for theme in sorted(counts):
            component = self._weighted_repeat(
                self.sensitive_base_H[theme],
                counts[theme],
            )
            exact_total += component
            displayed[theme] = self._display(component)
        return exact_total, displayed

    def _weighted_repeat(self, weight: float, count: int) -> float:
        return sum(weight * self._repeat_multiplier(index) for index in range(count))

    def _repeat_multiplier(self, zero_based_index: int) -> float:
        if zero_based_index < len(self.repeat_decay):
            return self.repeat_decay[zero_based_index]
        return self.repeat_decay[-1]

    @staticmethod
    def _normalize_text(value: object) -> str:
        normalized = unicodedata.normalize("NFKC", str(value or "")).casefold()
        return re.sub(r"\s+", " ", normalized).strip()

    @staticmethod
    def _normalize_subtype(value: object) -> str:
        normalized = unicodedata.normalize("NFKC", str(value or ""))
        normalized = re.sub(r"\s+", " ", normalized).strip()
        return normalize_subtype(normalized)

    @staticmethod
    def _contains_any(text: str, keywords: Iterable[str]) -> bool:
        return any(keyword and keyword in text for keyword in keywords)

    @staticmethod
    def _bucketize(value: float, thresholds: list[float], levels: list[str]) -> str:
        index = sum(value > threshold for threshold in thresholds)
        return levels[max(0, min(index, len(levels) - 1))]

    @staticmethod
    def _display(value: float) -> float:
        return round(float(value), 4)

    @staticmethod
    def _require_number(
        name: str,
        value: object,
        *,
        non_negative: bool = False,
        strictly_positive: bool = False,
    ) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be finite and non-negative numeric value")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{name} must be finite")
        if strictly_positive and number <= 0.0:
            raise ValueError(f"{name} must be positive")
        if non_negative and number < 0.0:
            raise ValueError(f"{name} must be finite and non-negative")
        return number

    @staticmethod
    def _load_json_object(path: Path) -> dict[str, Any]:
        def reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            payload: dict[str, Any] = {}
            for key, value in pairs:
                if key in payload:
                    raise ValueError(f"duplicate JSON key in {path.name}: {key}")
                payload[key] = value
            return payload

        payload = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=reject_duplicate_keys,
        )
        if not isinstance(payload, dict):
            raise ValueError(f"{path.name} must contain a JSON object")
        return payload
