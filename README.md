# Small In-House Decision Models for Business

Code, data splits, teacher labels and results for the paper *Small In-House Decision Models for Business: Fine-Tuning Qwen and Gemma Small Language Models on Gold Labels versus Open-Teacher Pseudo-Labels*.

Five small open models (Qwen3.5-0.8B, 2B and 4B; Gemma-4-E2B and E4B) are fine-tuned with LoRA as decision models for five business classification tasks, on gold labels, on pseudo-labels of an open decision model (Clef 27B or Perplexity Decider v1.1 27B) or on both, in 44 training runs. Large decision models used zero-shot and a fine-tuned ModernBERT serve as reference points.

## Repository layout

| Path | Content |
|---|---|
| `bp13/` | Data preparation, request records, prompts, readout, student training and evaluation (`student.py`), run queue (`queue.py`), latency, metrics, statistics and analysis |
| `bp13/runners/` | Clef and Clef-flash, Perplexity Decider (local), Jev and Perplexity Decisions API client, ModernBERT reference |
| `tests/` | Unit tests (readout, metrics, statistics, records, response parsing) |
| `scripts/` | Environment setup, model download, run launcher, final API retries, latency and analysis, hosted/local Perplexity agreement check |
| `verification/` | Independent re-computation of every table and of the numbers quoted in the paper (does not import `bp13`) |
| `data/tasks/<task>/` | Splits of every task (`train`, `val`, `test`, unlabelled `pool`) with gold labels, `meta.json` with the options; `data/tasks/manifest.json` lists sizes and test-split SHA-256 |
| `data/records/<task>/` | The input of every decision, exactly as the systems received it |
| `results/main/raw/<system>/<task>/<split>.jsonl.gz` | Every prediction; for `clef` and `pplx` also the teacher labels on the training splits and pools |
| `results/main/runs/` | Training statistics of every student run (steps, examples, loss, teacher agreement with the hidden gold labels) |
| `results/main/latency/` | Latency per backbone on the GPU (batches of 1 and 32) and on 36 CPU threads |
| `results/main/tables/` | Analysis tables |
| `results/main/recomputed/` | Output of `verification/` |
| `logs/` | Logs of the data build and of the full run |

## Tasks

| Task | Source | Licence | Options | Use |
|---|---|---|---|---|
| `banking77` | PolyAI `task-specific-datasets`, `banking_data` (GitHub) | CC BY 4.0 | 77 | in-domain |
| `bitext` | `bitext/Bitext-customer-support-llm-chatbot-training-dataset` (file v11, 27K responses) | CDLA-Sharing-1.0 | 27 | in-domain |
| `tw_sentiment` | `zeroshot/twitter-financial-news-sentiment` | MIT | 3 | in-domain |
| `tw_topic` | `zeroshot/twitter-financial-news-topic` | MIT | 20 | in-domain |
| `cfpb` | `davidheineman/consumer-finance-complaints-large`, archived CFPB Consumer Complaint Database, complaints received from July 2023 to May 2024, product category | Public domain | 11 | in-domain |
| `phrasebank` | `takala/financial_phrasebank`, sentences with at least 50% agreement | CC BY-NC-SA 3.0 | 3 | held-out (test only) |
| `fomc` | `gtfintechlab/fomc_communication` | CC BY-NC 4.0 | 3 | held-out (test only) |
| `clinc150` | `clinc/clinc_oos`, configuration `plus` | CC BY 3.0 | 151 | held-out (test only) |

In-domain tasks have 5,000 training, 500 validation and 1,000 test items and an unlabelled pool (2,500; 20,000 for CFPB). The texts remain under the licences of the original datasets; the PhraseBank and FOMC texts may only be used non-commercially.

## Students and runs

| Run name | Meaning |
|---|---|
| `<student>-G-s<seed>` | trained on the gold labels of the training splits (25,000 examples) |
| `<student>-T-<teacher>-s<seed>` | trained on the teacher's labels on the training splits and pools (55,000 examples) |
| `<student>-M-<teacher>-s<seed>` | gold labels of the training splits and the teacher's labels on the pools (55,000 examples) |
| `<student>-base` | untrained backbone, zero-shot |

Students: `qwen0.8b` (`Qwen/Qwen3.5-0.8B`), `qwen2b` (`Qwen/Qwen3.5-2B`), `qwen4b` (`Qwen/Qwen3.5-4B`), `gemmaE2b` (`google/gemma-4-E2B-it`), `gemmaE4b` (`google/gemma-4-E4B-it`). Teachers: `clef` (`Cloudflare/clef`) for every student, `pplx` (`perplexity-ai/pplx-decider-v1.1-27b`) for the 2B-class students. The full list of 44 runs is `bp13.config.runs()`. LoRA rank 16, alpha 32, dropout 0.05 on all linear layers; one epoch, AdamW, learning rate 2e-4, 3% warm-up, cosine decay, batches of 16, at most 2,048 tokens.

Zero-shot references: `clef`, `clef_flash` (`Cloudflare/clef-flash`), `pplx` (local), `pplx_api` (Perplexity Decisions API, `pplx-decider-v1.1-27b`) and `jev` (TypeSafe AI API, `jev-1.13.0`); `modernbert` is ModernBERT-large (`answerdotai/ModernBERT-large`) fine-tuned per task on the same gold training split. The hosted APIs were queried on 18 October 2026 and can change behind an unchanged model identifier.

The 44 trained LoRA adapters (PEFT 0.21.2, 4.8 GB) are distributed as assets of the GitHub release of this repository.

## Setup

Five Python 3.12 environments are used, because the models pin different library versions:

```bash
tcsh scripts/setup_server.csh
tcsh scripts/download_models.csh
```

`.venv` (vLLM stack, APIs, analysis), `.venv-clef` (transformers 5.10.2), `.venv-pplx` (transformers 5.17.0), `.venv-train` (student training, evaluation, ModernBERT and GPU latency; transformers 5.17.0, PEFT 0.21.2) and `.venv-cpu` (CPU latency). torch 2.13.0 is pinned to CUDA 12.9 builds. The experiments ran on four NVIDIA H100 NVL GPUs and an Intel Xeon Platinum 8452Y (36 cores).

API keys are read from environment variables only:

```bash
export TYPESAFE_API_KEY=...
export PERPLEXITY_API_KEY=...
```

## Running

```bash
bash scripts/launch_tmux.sh prepare
bash scripts/launch_tmux.sh full
```

`launch_tmux.sh full` starts the teachers and references, one student-queue worker per GPU (student runs on teacher labels start when the teacher's labels are complete) and a final job (`scripts/finish_after_run.sh`) that retries failed API requests, checks the agreement of the hosted and local Perplexity Decider, measures latency and writes the tables (`python -m bp13.analyze --run-name main`). All runners and workers are resumable.

## Reproducing the tables from the stored predictions

```bash
find . -name "*.jsonl.gz" -exec gunzip {} +
python -m bp13.analyze --run-name main
python verification/verify_bp13.py . results/main/recomputed
python verification/extras_bp13.py . results/main/recomputed
python verification/derived_bp13.py . results/main/recomputed
python -m pytest tests
```

`verify_bp13.py` recomputes every table with its own code and compares it cell by cell with `results/main/tables` (report in `verify_report.txt`); `extras_bp13.py` and `derived_bp13.py` compute the data facts and the summaries quoted in the paper.

## Licence

The code is released under the Apache License 2.0. Data texts remain under the licences of their sources (see Tasks).
