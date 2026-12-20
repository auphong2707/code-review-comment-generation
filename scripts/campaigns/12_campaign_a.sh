#!/usr/bin/env bash
# Campaign A — TransReview seed replicates (run via scripts/pool/run_chunk.sh on A100-vast).
RCG_PHASE=12
source "${RCG_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/campaigns/common.sh"

WANDB_TAGS="${WANDB_TAGS:-campaignA}"
RUN_P0="${RUN_P0:-1}"
RUN_P1="${RUN_P1:-0}"
# Seed 42 is the archived paper run of each configuration (paper/generated/seed42_paper_reuse.json);
# the campaign trains seeds 1 and 2 under the A100 profile. 7B models repeat seeds
# for one method only (A_7B_METHODS).
SEEDS="${SEEDS:-1 2}"
A_7B_METHODS="${A_7B_METHODS:-lora}"

# ===========================================================================
# P0 — seed replicates, TransReview, paper LRs (28 runs)
# ===========================================================================
if [[ "$RUN_P0" == "1" ]]; then
    banner "campaign A / P0 — TransReview seed replicates (order: seq2seq, 0.5B, 7B)"

    REPLICATES=(
        "codet5      ia3   0.0001"
        "codet5      lora  0.001"
        "codet5      qlora 5e-05"
        "codet5      fmft  0.0005"
        "plbart      ia3   5e-05"
        "plbart      lora  1e-05"
        "plbart      qlora 1e-05"
        "plbart      fmft  0.0001"
        "qwen25-0.5b ia3   0.0005"
        "qwen25-0.5b lora  0.0005"
        "qwen25-0.5b qlora 0.001"
        "qwen25-0.5b fmft  5e-05"
        "qwen25      ia3   0.001"
        "qwen25      lora  5e-05"
        "qwen25      qlora 5e-05"
        "qwen15      ia3   1e-05"
        "qwen15      lora  5e-05"
        "qwen15      qlora 5e-05"
    )
    for row in "${REPLICATES[@]}"; do
        read -r model method lr <<<"$row"
        if [[ "$model" == qwen25 || "$model" == qwen15 ]] && [[ " $A_7B_METHODS " != *" $method "* ]]; then
            continue
        fi
        for seed in $SEEDS; do
            train_official "a_p0_${model}_${method}_seed${seed}" trans_review \
                "$model" "$method" "$lr" --seed "$seed"
        done
    done
fi

# ===========================================================================
# P1 — HP transfer: full-data LR grid for two representative configs (optional)
# ===========================================================================
if [[ "$RUN_P1" == "1" ]]; then
    banner "campaign A / P1 — full-data LR grid for two representative configs"

    for lr in 1e-05 5e-05 0.0001 0.0005 0.001; do
        train_official "a_p1_hp_codet5_lora_$lr" trans_review codet5 lora "$lr"
    done
    for lr in 1e-05 5e-05 0.0001 0.0005 0.001; do
        train_official "a_p1_hp_qwen05b_lora_$lr" trans_review qwen25-0.5b lora "$lr"
    done
fi

finish_report
