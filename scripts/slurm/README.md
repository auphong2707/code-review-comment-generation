# A100 80GB Revision Campaign Definitions (`scripts/slurm/`)

These six files define the canonical Phase 3 revision steps. On `A100-vast`, they execute through [`scripts/a100/revision.slurm`](../a100/README.md) and the 226-task pool scheduler (`scripts/pool/pool.sh` → `scripts/pool/run_chunk.sh`).

| File | Scope |
|---|---|
| `00_07_infrastructure.sbatch` | Unit/mock checks, training lifecycle pilots, ICL and judge memory pilots, bounded real ICL/judge checks |
| `12_campaign_a.sbatch` | TransReview seed replicates (seeds `1`, `2`; seed `42` reuses archived paper outputs) |
| `13_campaign_b.sbatch` | TransReview DoRA runs (paired against archived paper LoRA controls) |
| `14_campaign_c.sbatch` | ICL `v2` runs (`0`, `3`, `5`, `10`-shot random × seeds + BM25; CodeReviewer on the 2,000-row stratified subset) |
| `15_campaign_d.sbatch` | `Qwen2.5-Coder-14B-Instruct` QLoRA 3-point LR sweep → official run on TransReview |
| `16_campaign_j.sbatch` | Qwen revision judging (`k=1`) and Llama-3.1-8B-Instruct legacy/revision judging (`k=1`) |

`common.sh` owns shared batch sizes, GPU preflight checks, signal forwarding, and `run_step` logging.

## Attention Backend and Batch Sizes (`common.sh`)

| Workload | SDPA (`RCG_A100_ATTENTION=sdpa`) | Eager (`RCG_A100_ATTENTION=eager`, `A100-vast` PyTorch 2.0.1) |
|---|---|---|
| Training generation (`GEN_BS`) | `codet5=32`, `plbart=32`, `qwen25-0.5b=64`, `qwen25=16`, `qwen15=8`, `qwen25-14b=16` | Same as SDPA |
| ICL generation (`ICL_BS`) | `qwen25-0.5b=64`, `qwen25=16`, `qwen15=8` | `qwen25-0.5b=16`, `qwen25=8`, `qwen15=4` |
| Judge batch (`JUDGE_BS`) | `16` (`4096` token budget) | `2` (Llama `4096`; Qwen `6144` → single rows up to `12,288` tokens) |
| Pool concurrency (`RCG_POOL_MAX_PER_GPU`) | `4` tasks/GPU (within `70 GiB` budget) | `1` task/GPU |

Selecting `RCG_A100_ATTENTION=eager` automatically routes outputs to isolated roots (`assets/results/revision-a100-eager`, `assets/results/a100-eager-preflight`, `assets/results/a100-eager-judges`).

## Static Shell Previews (No GPU Required)

```bash
for script in scripts/slurm/*.sh scripts/slurm/*.sbatch; do bash -n "$script"; done
for sbatch in scripts/slurm/*.sbatch; do DRY=1 RCG_JSON=0 RCG_PYTHON=/bin/false bash "$sbatch" >/dev/null; done
```

## Admission and Recovery Guarantees

- **Hardware admission**: `tools/a100_preflight.py` and `tools/a100_inference_probe.py` require a full NVIDIA A100 80GB (`79–81 GiB`, non-MIG) with peak reserved VRAM `<= 76 GiB`, bound to `runtime_digest()`.
- **Checkpoint and journal recovery**: Before walltime expiry, `pool.sh` sends `USR1`; `common.sh` forwards it to the worker process group and exits `75` after state commits. Training checkpoints every `RCG_RECOVERY_STEPS` (`100`) steps, test/ICL predictions journal per row, and judge runs cache per `(sample, run_index)` in JSONL.
