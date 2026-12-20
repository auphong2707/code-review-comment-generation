# `A100-vast` Campaign Step Definitions (`scripts/campaigns/`)

Plain Bash step definitions executed by [`scripts/a100/revision.slurm`](../a100/README.md) through the 226-task pool scheduler (`scripts/pool/pool.sh` → `scripts/pool/run_chunk.sh`). [`revision.slurm`](../a100/revision.slurm) is the **only** Slurm batch file in the repository; these scripts never carry standalone `#SBATCH` headers.

| Script | Scope |
|---|---|
| `00_07_infrastructure.sh` | Unit/mock checks, training lifecycle pilots, ICL and judge memory pilots, bounded real ICL/judge checks |
| `12_campaign_a.sh` | TransReview seed replicates (`seeds 1, 2`; seed `42` reuses archived paper outputs) |
| `13_campaign_b.sh` | TransReview `DoRA` runs (paired against archived paper `LoRA` controls) |
| `14_campaign_c.sh` | ICL `v2` runs (`0`, `3`, `5`, `10`-shot random × seeds + BM25; CodeReviewer on the 2,000-row stratified subset) |
| `15_campaign_d.sh` | `Qwen2.5-Coder-14B-Instruct` QLoRA 3-point LR sweep → official run on TransReview |
| *(Judge shards)* | Handled directly by [`scripts/pool/split_work.sh`](../pool/split_work.sh) (`48` Qwen revision + `18` Llama legacy + `48` Llama revision shards + `3` summaries) |

`common.sh` owns `A100-vast` batch sizes, GPU preflight checks, signal forwarding, and `run_step` logging.

## `A100-vast` Fixed Runtime Parameters (`common.sh`)

- **Attention & dataset mapping**: `eager` attention (`PyTorch 2.0.1 + CUDA 11.7`) and `RCG_DATASET_SERIAL=1`.
- **Output roots**: `assets/results/revision-a100-eager`, `assets/results/a100-eager-preflight`, `assets/results/a100-eager-judges`.
- **Training generation (`GEN_BS`)**: `codet5=32`, `plbart=32`, `qwen25-0.5b=64`, `qwen25=16`, `qwen15=8`, `qwen25-14b=16`.
- **ICL generation (`ICL_BS`)**: `qwen25-0.5b=16`, `qwen25=8`, `qwen15=4`.
- **Judge batch (`JUDGE_BS`)**: `2` (Llama token budget `4096`; Qwen token budget `6144` admitting single rows up to `12,288` tokens).
- **Pool concurrency (`RCG_POOL_MAX_PER_GPU`)**: `1` active task per GPU.

## Static Shell Previews (No GPU Required)

```bash
for script in scripts/campaigns/*.sh; do bash -n "$script"; done
for script in scripts/campaigns/[0-9]*.sh; do DRY=1 RCG_JSON=0 RCG_PYTHON=/bin/false bash "$script" >/dev/null; done
```
