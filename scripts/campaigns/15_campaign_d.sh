#!/usr/bin/env bash
# Campaign D — Qwen2.5-Coder-14B-Instruct QLoRA (run via scripts/pool/run_chunk.sh on A100-vast).
RCG_PHASE=15
source "${RCG_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/campaigns/common.sh"

if [[ "${RUN_14B_LORA:-0}" == 1 || "${RUN_P2:-0}" == 1 ]]; then
    echo "Ordinary 14B LoRA is not enabled in this conservative profile; qualify it separately on A100-vast." >&2
    exit 2
fi
# 14B trains on TransReview: three LR sweeps on 20% of the data, then the official
# run at the best sweep LR on the full set.
dataset=trans_review
train_sweep "d_${dataset}_qlora_sweep" "$dataset" qwen25-14b qlora 0 2 0.2
lr=5e-05
if selected "d_${dataset}_qlora_official"; then lr=$(best_sweep_lr "$REVISION_ROOT/$dataset/sweeps" qwen25_14b_qlora); fi
train_official "d_${dataset}_qlora_official" "$dataset" qwen25-14b qlora "$lr"
echo "UNAVAILABLE: ordinary 14B LoRA and all 14B CodeReviewer runs; report the missing evidence explicitly."

finish_report
