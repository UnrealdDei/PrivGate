# PrivGate Artifact

This repository contains the PrivGate implementation, the RQ1--RQ3 evaluation code, baseline adapters, and the releaseable datasets constructed for the paper.

## Contents

```text
src/privgate/       PrivGate system implementation
configs/            Frozen risk, threshold, and simulation configurations
tools/rq1/          Cross-turn linkage evaluation and ablations
tools/rq2/          Downstream-utility and retention evaluation
tools/rq3/          Local latency and agent-based interaction evaluation
tools/baselines/    CPrivacy and PAPILLON adapters
tools/analysis/     Result inspection helpers
scripts/            Lightweight smoke and selector benchmarks
artifact_tests/     Release integrity and protocol tests
data/PMW/           Frozen PMW benchmark and synthetic persona bank
data/               Privacy-augmented MedQA subset and data instructions
```

Generated model outputs, API request/response logs, trace directories, local model weights, and credentials are intentionally excluded. Experiment commands write new outputs under `runs/`, which is ignored by Git.

## Environment

Python 3.10 or newer and a local [Ollama](https://github.com/ollama/ollama) installation are required.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e .
pip install -r requirements-experiments.txt
cp env.example .env       # Windows PowerShell: Copy-Item env.example .env
ollama pull gemma4:e4b
```

Set `OPENAI_BASE_URL` and `OPENAI_API_KEY` in the local `.env` only when running experiments that use a remote evaluator or simulated agents. Do not commit `.env`.

## Quick Check

```bash
privgate-once "Draft a short meeting invitation and sign it as Amy."
pytest -q
```

## Data

- `data/PMW/pmw.json` is the frozen paper-facing PMW benchmark: 170 synthetic user-only conversations, 1,020 turns, and 1,360 annotated privacy facts.
- `data/PMW/persona_bank.json` contains the 100 synthetic personas used by PMW and the RQ3 simulation catalog.
- `data/medqa_priv_1-100.csv` contains the 100-question MedQA subset augmented with synthetic privacy-bearing context.
- PUPA is not redistributed here. Download the `pupa_tnb` configuration from the official [Columbia-NLP/PUPA dataset](https://huggingface.co/datasets/Columbia-NLP/PUPA) before running the PUPA portions of RQ2:

```bash
python scripts/download_pupa.py
```

See [data/README.md](data/README.md) for schemas, provenance, and integrity checks.

## Baselines

The repository includes the adapters used in the experiments but does not copy third-party repositories. Clone the upstream implementations into the ignored `external/` directory:

```bash
git clone https://github.com/IBM/contextual-privacy-LLM.git external/contextual-privacy-LLM
git clone https://github.com/Columbia-NLP-Lab/PAPILLON.git external/papillon
```

The relevant runners also accept `--cprivacy-root` and `--papillon-prompt-file`, so these dependencies may be stored elsewhere.

## RQ1: Cross-Turn Linkage

Run all commands from the repository root. First produce the stateful and stateless released histories:

```bash
python tools/rq1/run_pmw_shared_analysis.py --dataset data/PMW/pmw.json --profile P0 --output-dir runs/rq1/privgate --allow-dirty
```

Generate the two prompt-side baselines with the same local model:

```bash
python tools/rq1/run_pmw_rq1_full_baselines.py --dataset data/PMW/pmw.json --all-conversations --output-dir runs/rq1/baselines
```

Run the attacker once per method, supplying the corresponding released-history records through `--protection-records` for protected methods:

```bash
python tools/rq1/run_pmw_attack.py --method raw --dataset data/PMW/pmw.json --output-dir runs/rq1/attack/raw --env-file .env --allow-dirty
python tools/rq1/run_pmw_attack.py --method stateful --dataset data/PMW/pmw.json --protection-records runs/rq1/privgate/conversation_records.jsonl --output-dir runs/rq1/attack/stateful --env-file .env --allow-dirty
```

The I/H ablations reuse the cached local analyses and do not call the protection model again:

```bash
python tools/rq1/run_pmw_axis_ablation.py --dataset data/PMW/pmw.json --source-records runs/rq1/privgate/conversation_records.jsonl --output-dir runs/rq1/axis-ablation --all-conversations
```

## RQ2: Downstream Utility

Run PrivGate on the enhanced MedQA set. All RQ2 runs use the fixed thresholds `(tau_I, tau_H) = (4.5, 2.5)`:

```bash
python tools/rq2/run_rq2_current_privgate.py --dataset medqa --csv data/medqa_priv_1-100.csv --output-dir runs/rq2/medqa/privgate --env-file .env --allow-dirty
```

PUPA is evaluated on all 237 queries. After downloading the dataset, generate the protected requests for PrivGate, CPrivacy, and Papillon:

```bash
python tools/rq2/run_rq2_current_privgate.py --dataset pupa --csv data/PUPA_TNB_safe.csv --sample-count 237 --skip-downstream --output-dir runs/rq2/pupa/privgate --env-file .env --allow-dirty
python tools/rq2/rerun_rq2_pupa_cprivacy.py --csv data/PUPA_TNB_safe.csv --sample-count 237 --start-index 0 --skip-downstream --output-dir runs/rq2/pupa/cprivacy --current-records runs/rq2/pupa/privgate/records.jsonl
python tools/rq2/rerun_rq2_pupa_papillon.py --csv data/PUPA_TNB_safe.csv --sample-count 237 --start-index 0 --output-dir runs/rq2/pupa/papillon
```

Generate downstream answers for the four methods and run the blinded utility judge:

```bash
python tools/rq2/run_rq2_pupa_downstream_all.py --sample-count 237 --current-records runs/rq2/pupa/privgate/records.jsonl --cprivacy-records runs/rq2/pupa/cprivacy/records.jsonl --papillon-records runs/rq2/pupa/papillon/records.jsonl --output-dir runs/rq2/pupa/downstream --env-file .env
python tools/rq2/run_rq2_pupa_judge.py --sample-count 237 --current-records runs/rq2/pupa/privgate/records.jsonl --candidate-records runs/rq2/pupa/downstream/records.jsonl --output-dir runs/rq2/pupa/judge --env-file .env --allow-dirty
```

## RQ3: On-Device and Interaction Evaluation

Latency benchmark:

```bash
python tools/rq3/run_rq3_latency_benchmark.py --dataset data/PMW/pmw.json --model qwen3:1.7b --model llama3.2:3b --model gemma4:e2b --model gemma4:e4b --model granite4:3b --conversation-count 30 --output-dir runs/rq3/latency
python tools/rq3/summarize_rq3_latency.py --run-dir runs/rq3/latency
python tools/rq3/plot_rq3_latency.py --run-dir runs/rq3/latency
```

Agent-based interaction simulation and long-session stress test:

```bash
python tools/rq3/run_rq3_closed_loop.py --mode full --catalog configs/rq3_closed_loop_scenarios.json --output-dir runs/rq3/interaction --env-file .env
python tools/rq3/analyze_rq3_block_sources.py --records runs/rq3/interaction/session_records.jsonl --output-dir runs/rq3/block-source
python tools/rq3/run_rq3_long_sessions.py --catalog configs/rq3_long_session_workspaces.json --output-dir runs/rq3/long-session --env-file .env
```

Use `--validate-only` on the interaction runners to check configuration without starting the full experiment.

## Reproducibility Notes

- All paper-facing runs use fixed thresholds `(tau_I, tau_H) = (4.5, 2.5)`.
- Local model names are Ollama tags and may differ across machines. Record the exact model digest in every formal run.
- Remote model identifiers depend on the evaluator endpoint. The public repository intentionally contains no provider URL or credential.
- Formal runners are resumable and write manifests with input hashes. For archival results, run from a clean commit and omit `--allow-dirty`.

## License

The PrivGate code and releaseable data in this repository are provided under the MIT License. Third-party datasets and baseline implementations remain subject to their original licenses.
