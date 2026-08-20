from __future__ import annotations

import csv
import json
from pathlib import Path

from privgate.config import Config
from privgate.stages.risk_assessor import RiskAssessor


ROOT = Path(__file__).resolve().parents[1]


def test_core_config_loads() -> None:
    config = Config.from_overrides(profile="P0")
    profile = RiskAssessor(config, config_root=ROOT / "configs").get_profile("P0")
    assert profile.tau_I == 4.5
    assert profile.tau_H == 2.5


def test_release_data_shape() -> None:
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
    assert (len(pmw), len(turns), len(facts)) == (170, 1020, 1360)
    assert len(personas) == 100
    assert len(medqa) == 100
