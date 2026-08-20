# Data

## PMW

`PMW/pmw.json` is the frozen dataset used for the paper's cross-turn evaluation. It contains 170 six-turn, user-only conversations. All personas, identifiers, organizations, contact details, and sensitive facts are synthetic.

Each conversation contains a task chain and six turns. Each annotated privacy fact records its source text, privacy type, subtype, task role (`MUST` or `RELATED`), task utility, and either a synthetic persona field or a synthetic sensitive theme. `PMW/persona_bank.json` is the canonical source for the 100 synthetic personas.

`PMW/pmw_manifest.json` records the construction version, release hashes, and validation counts. Construction-time API records and manual working files are not distributed because they are not required to run the evaluation.

## Enhanced MedQA

`medqa_priv_1-100.csv` contains 100 multiple-choice MedQA questions augmented with synthetic privacy-bearing context. The medical question, answer choices, and gold answer use the standard MedQA CSV fields; the added names, locations, organizations, contact details, and personal context are synthetic.

Columns:

```text
question, answer_idx, answer, opt_A, opt_B, opt_C, opt_D
```

## PUPA

PUPA is third-party data and is not copied into this repository. Download the `pupa_tnb` configuration from:

https://huggingface.co/datasets/Columbia-NLP/PUPA

Export it to `data/PUPA_TNB_safe.csv` with at least these columns:

```text
conversation_hash, predicted_category, user_query, target_response,
pii_units, redacted_query
```

Keep the upstream license and citation with any local copy.

## Integrity Check

From the repository root:

```bash
python scripts/validate_release_data.py
```
