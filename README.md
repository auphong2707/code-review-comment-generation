# Automated Code Review Comment Generation: FMFT, PEFT, and ICL Benchmark

Empirical benchmark and evaluation suite comparing adaptation strategies for automated code-review comment generation across encoder-decoder and decoder-only large language models, evaluated by lexical/semantic metrics and rubric-based LLM-as-Judge evaluators.

## Project Phases

1. **Phase 1 — Code-Review Adaptation Benchmark**: Unified training, evaluation, and In-Context Learning (ICL) across `CodeT5-base`, `PLBART-base`, `Qwen2.5-0.5B-Instruct`, `CodeQwen1.5-7B-Chat`, and `Qwen2.5-Coder-7B-Instruct` on **TransReview** and **CodeReviewer** (`src/train.py`, `src/training/`, `src/icl_inference.py`, `src/re_eval_model.py`, `src/evaluation/`).
2. **Phase 2 — LLM-as-Judge Evaluator**: Pointwise 5-dimension rubric judge (`c/g/a/s/q`) powered by `Qwen2.5-Coder-3B-Instruct` with deterministic JSONL caching and batch table scoring (`src/llm_as_judge/`, `tools/update_llm_judge_tables.py`, baseline manuscript under `assets/proposals/phase_02_llm_as_judge/`).
3. **Phase 3 — JSS Major Revision (`A100-vast` + Hugging Face)**: Multi-seed TransReview replication, `DoRA`, `Qwen2.5-Coder-14B-Instruct` QLoRA scale point, ICL `v2` + BM25 retrieval, and cross-family `Llama-3.1-8B-Instruct` judge (`scripts/a100/revision.slurm`, `scripts/pool/`, `scripts/slurm/`).

All datasets, legacy judge inputs, and campaign outputs synchronize through a single public Hugging Face dataset repository: [`PhucInAI/code-review-comment-generation`](https://huggingface.co/datasets/PhucInAI/code-review-comment-generation).

## Repository Structure

```text
├── src/
│   ├── train.py                  # Unified training entry point (--dry-run, --smoke, --memory-profile a100)
│   ├── training/                 # Training pipelines and configurations
│   │   ├── registry.py           # (model, method) resolution and experiment naming
│   │   ├── specs.py              # Frozen Phase 1 training specifications (generated)
│   │   ├── specs_revision.py     # Derived Phase 3 specs (DoRA, GaLore, Qwen2.5-Coder-14B)
│   │   ├── protocols.py          # Per-dataset protocol overrides (archived TransReview)
│   │   ├── memory_profile.py     # A100 80GB memory profile policy
│   │   ├── recovery.py           # Checkpoints, run locks, and per-row prediction journals
│   │   ├── resources.py          # VRAM, timing, and parameter telemetry
│   │   ├── peft_setup.py         # PEFT and TrainingArguments builders
│   │   ├── runner_common.py      # Shared setup, slicing, metrics, and save/upload lifecycle
│   │   ├── causal_runner.py      # Decoder-only (Qwen family) training & test pipeline
│   │   └── seq2seq_runner.py     # Encoder-decoder (CodeT5 / PLBART) training & test pipeline
│   ├── icl/                      # ICL prompt builders (v1/v2), naming, and random/BM25 selection
│   ├── icl_inference.py          # In-Context Learning inference entry point
│   ├── re_eval_model.py          # Checkpoint re-evaluation entry point
│   ├── evaluation/
│   │   └── metrics.py            # Shared BLEU-4, Exact Match, ROUGE, BERTScore, METEOR
│   ├── llm_as_judge/             # Rubric LLM-as-Judge (Qwen + HF-chat Llama backends, JSONL cache)
│   ├── utils/                    # Constants, dataset preparation, custom causal Trainer, PyTorch shim
│   └── tests/                    # Pytest unit, parity, recovery, and campaign test suite
├── tools/                        # Judge table driver, A100 preflight probes, sweep LR selector, status checker
├── scripts/
│   ├── a100/                     # Single Slurm launcher/job (revision.slurm) + Bash mock gate
│   ├── pool/                     # 226-task dependency & GPU-packing scheduler + fetch_judge_models.sh
│   └── slurm/                    # Campaign step definitions (00_07, 12_A..16_J) and common.sh
├── paper/generated/              # Committed deterministic subsets and seed-42 reuse manifest
├── assets/                       # Gitignored datasets, frozen paper outputs, judge cache, and logs
├── run_training.sh               # CLI wrapper dispatching to python -m src.train
├── ICL_README.md                 # In-Context Learning CLI & JSON schema guide
├── LLM_AS_JUDGE.md               # LLM-as-Judge CLI, rubric, and table-scoring guide
├── pyproject.toml                # Project metadata and pytest configuration
└── requirements.txt              # Python package pins for A100-vast
```

## Models and Adaptation Matrix

| Model | Family | Registry Key | FMFT | IA3 | LoRA | QLoRA | DoRA (Phase 3) | ICL |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `Salesforce/codet5-base` | Seq2Seq | `codet5` | ✅ | ✅ | ✅ | ✅ | ✅ | — |
| `uclanlp/plbart-base` | Seq2Seq | `plbart` | ✅ | ✅ | ✅ | ✅ | ✅ | — |
| `Qwen/Qwen2.5-0.5B-Instruct` | Causal | `qwen25-0.5b` | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| `Qwen/CodeQwen1.5-7B-Chat` | Causal | `qwen15` | — | ✅ | ✅ | ✅ | ✅ | ✅ |
| `Qwen/Qwen2.5-Coder-7B-Instruct` | Causal | `qwen25` | — | ✅ | ✅ | ✅ | ✅ | ✅ |
| `Qwen/Qwen2.5-Coder-14B-Instruct` | Causal | `qwen25-14b` | — | — | ✅* | ✅ | — | — |

*\*14B QLoRA runs in the `A100-vast` Campaign D revision scope. Experimental P-Tuning v2 and GaLore specs exist in `src/training/` for research completeness.*

## Datasets and Hugging Face Sync

- **TransReview** (`--dataset trans_review`): Function-level review generation (`assets/data/Trans_Review/`).
- **CodeReviewer** (`--dataset acra_by_ls_pt`): Diff-level review generation (`assets/data/Code_Review/`).

All inputs and revision outputs transfer exclusively through Hugging Face (`PhucInAI/code-review-comment-generation`) and `scripts/pool/fetch_judge_models.sh`:

```bash
# On A100-vast login node: sync datasets, 54 legacy judge inputs, and completed revision results
bash scripts/a100/revision.slurm --hf-sync-only

# Download Qwen2.5-Coder-3B-Instruct and Llama-3.1-8B-Instruct judge weights from HF
bash scripts/pool/fetch_judge_models.sh
```

## Server Execution (`A100-vast` Only)

All GPU training, ICL inference, judge scoring, and full `pytest` runs execute on the `A100-vast` Slurm cluster (NVIDIA A100 80GB, Conda environment `dieuvh_phuc_codereview`). Full setup and job management instructions live in [scripts/a100/README.md](scripts/a100/README.md).

```bash
conda activate dieuvh_phuc_codereview
export RCG_A100_ATTENTION=eager RCG_DATASET_SERIAL=1

# Run unit tests
WANDB_MODE=offline python -m pytest

# Preview or submit the 226-task revision campaign (default: 1 x A100 80GB)
bash scripts/a100/revision.slurm --preview
bash scripts/a100/revision.slurm --gpus 1
bash scripts/a100/revision.slurm --status
```

### Direct Single-Run Commands (on `A100-vast`)

```bash
# Print resolved training configuration as JSON (torch-free dry run)
TRAIN_DRY_RUN=1 bash run_training.sh qwen25 lora fixed 5e-5

# Single official fine-tuning run
TRAIN_EXTRA_ARGS="--attn-implementation eager" bash run_training.sh codet5 fmft fixed 1e-4
TRAIN_EXTRA_ARGS="--attn-implementation eager" bash run_training.sh qwen25 lora fixed 1e-5

# In-Context Learning (prompt v2, eager attention)
python -m src.icl_inference --model_name qwen25 --dataset trans_review \
  --num_examples 5 --selection_method bm25 --prompt-version v2 --attn-implementation eager
```

### Local Verification (No GPU, No Extra Python Env)

```bash
bash scripts/a100/check_job.sh
bash scripts/pool/check_pool.sh
TRAIN_DRY_RUN=1 PYTHON=/usr/bin/python3 bash run_training.sh qwen25 lora fixed 5e-5
/usr/bin/python3 tools/update_llm_judge_tables.py --mock --limit-jobs 1 --limit-samples 3 --out-root /tmp/rcg-tables-mock
```
