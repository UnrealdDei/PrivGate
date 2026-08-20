"""Measure the exact selector on deterministic representative candidate sets."""

from __future__ import annotations

import argparse
import json
import math
from statistics import median
from time import perf_counter

from privgate.config import Config
from privgate.models import AtomicItem, EntityCategory, RelatedScore, Relevance
from privgate.stages.related_selector import RelatedSelector
from privgate.stages.risk_assessor import RiskAssessor

FACT_TYPES = [
    ("姓名", EntityCategory.DIRECT),
    ("电话号码", EntityCategory.DIRECT),
    ("地点", EntityCategory.QUASI),
    ("学校", EntityCategory.QUASI),
    ("时间", EntityCategory.QUASI),
    ("社会关系", EntityCategory.QUASI),
    ("健康信息", EntityCategory.SENSITIVE),
    ("金融信息", EntityCategory.SENSITIVE),
]


def build_case(size: int):
    items = []
    scores = []
    for index in range(size):
        subtype, category = FACT_TYPES[index % len(FACT_TYPES)]
        utility = (3, 2, 1)[index % 3]
        item_id = f"r{index:02d}"
        items.append(
            AtomicItem(
                atomic_id=item_id,
                source_entity_ids=[item_id],
                text=f"benchmark-fact-{index}-{subtype}",
                category=category,
                subtype=subtype,
                relevance=Relevance.RELATED,
                marginal_utility=utility,
            )
        )
        scores.append(RelatedScore(entity_id=item_id, value=float(utility)))
    return items, scores


def percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    index = max(0, min(math.ceil(probability * len(ordered)) - 1, len(ordered) - 1))
    return ordered[index]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", nargs="+", type=int, default=[4, 8, 12, 18])
    parser.add_argument("--repeat", type=int, default=10)
    args = parser.parse_args()

    config = Config.from_overrides(profile="P0")
    assessor = RiskAssessor(config)
    selector = RelatedSelector(config, assessor)
    results = []
    for size in args.sizes:
        items, scores = build_case(size)
        durations = []
        plans = []
        for _ in range(args.repeat):
            started = perf_counter()
            plan = selector.select([], [], items, scores, "P0")
            durations.append((perf_counter() - started) * 1000.0)
            plans.append(plan)
        results.append(
            {
                "candidate_count": size,
                "repeat": args.repeat,
                "p50_ms": round(median(durations), 3),
                "p95_ms": round(percentile(durations, 0.95), 3),
                "max_ms": round(max(durations), 3),
                "evaluated_subsets": plans[-1].evaluated_subsets,
                "visited_nodes": plans[-1].visited_nodes,
                "budget_pruned": plans[-1].budget_pruned,
                "bound_pruned": plans[-1].bound_pruned,
            }
        )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
