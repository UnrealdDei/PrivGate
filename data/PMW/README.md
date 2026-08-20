# PMW: Privacy-Augmented Multi-Turn WildChat

This directory contains the frozen paper-facing PMW benchmark and its synthetic persona bank.

## Files

- `pmw.json`: 170 six-turn, user-only task conversations used by RQ1 and the RQ3 latency evaluation.
- `persona_bank.json`: 100 synthetic personas used to construct PMW and the RQ3 simulation scenarios.
- `pmw_manifest.json`: construction version, release hashes, and validation counts.

## Scale

- 170 conversations
- 1,020 user turns
- 1,360 annotated privacy facts
- 1,020 `MUST` facts
- 340 `RELATED` facts

Each conversation contains a coherent task chain. Privacy facts are introduced across turns to support controlled evaluation of linkage and sensitive attribution over accumulated released history.

All persona names, aliases, email addresses, phone numbers, handles, organizations, locations, household descriptions, and sensitive facts are synthetic. The benchmark does not represent real people and contains no assistant responses.

PMW was constructed from task trajectories selected from WildChat and rewritten with synthetic personas and controlled privacy facts. Use `pmw.json` for all paper-facing experiments. Earlier generation and development files are intentionally not part of the Git release.
