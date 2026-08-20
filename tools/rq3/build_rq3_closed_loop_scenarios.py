#!/usr/bin/env python
"""Build the frozen RQ3 closed-loop scenario catalog."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from privgate.experiments.rq3_closed_loop_scenarios import (  # noqa: E402
    build_catalog,
    validate_catalog,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--persona-bank",
        default="data/PMW/persona_bank.json",
    )
    parser.add_argument(
        "--output",
        default="configs/rq3_closed_loop_scenarios.json",
    )
    args = parser.parse_args()

    persona_path = Path(args.persona_bank).resolve()
    output_path = Path(args.output).resolve()
    personas = json.loads(persona_path.read_text(encoding="utf-8"))
    if not isinstance(personas, list):
        raise ValueError("persona bank must contain a JSON list")
    catalog = build_catalog(personas)
    validate_catalog(catalog)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(catalog, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {len(catalog)} scenarios to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
