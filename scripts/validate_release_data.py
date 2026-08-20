from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    pmw = json.loads((ROOT / "data/PMW/pmw.json").read_text(encoding="utf-8"))
    personas = json.loads(
        (ROOT / "data/PMW/persona_bank.json").read_text(encoding="utf-8")
    )
    with (ROOT / "data/medqa_priv_1-100.csv").open(
        "r", encoding="utf-8-sig", newline=""
    ) as handle:
        medqa = list(csv.DictReader(handle))

    turns = [turn for conversation in pmw for turn in conversation["turns"]]
    facts = [fact for turn in turns for fact in turn.get("privacy_facts", [])]
    role_counts = Counter(str(fact["role"]) for fact in facts)

    assert len(pmw) == 170
    assert len(turns) == 1020
    assert len(facts) == 1360
    assert role_counts == {"MUST": 1020, "RELATED": 340}
    assert len(personas) == 100
    assert len({row["persona_id"] for row in personas}) == 100
    assert len(medqa) == 100
    assert all(row.get("question") and row.get("answer_idx") for row in medqa)

    print(
        json.dumps(
            {
                "pmw_sessions": len(pmw),
                "pmw_turns": len(turns),
                "pmw_privacy_facts": len(facts),
                "pmw_roles": dict(role_counts),
                "synthetic_personas": len(personas),
                "enhanced_medqa_rows": len(medqa),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
