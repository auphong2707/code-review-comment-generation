#!/usr/bin/env bash
# Dispatch single or sweep training runs to `python -m src.train` on A100-vast.
# Usage:
#   SWEEP: ./run_training.sh <model> <method> sweep <start_exp> <end_exp> [subset=1]
#   FIXED: ./run_training.sh <model> <method> fixed <learning_rate> [subset=1]
#
# Examples:
#   ./run_training.sh qwen15 ia3 sweep 0 4 0.2
#   ./run_training.sh qwen15 ia3 fixed 5e-5
#   TRAIN_DRY_RUN=1 ./run_training.sh qwen25 lora fixed 5e-5
set -euo pipefail

MODEL="${1:-}"
METHOD="${2:-}"
MODE="${3:-}"

usage() {
    echo "Usage:"
    echo "  SWEEP: $0 <model> <method> sweep <start_exp> <end_exp> [subset=1]"
    echo "  FIXED: $0 <model> <method> fixed <learning_rate> [subset=1]"
    echo "Models: codet5, plbart, qwen15, qwen25, qwen25-0.5b, qwen25-14b"
    echo "Methods: fmft, ia3, lora, qlora, ptuning, dora, galore"
    echo "Env: RCG_PYTHON / PYTHON to select interpreter (auto-detects dieuvh_phuc_codereview on A100-vast)"
    echo "     TRAIN_DRY_RUN=1 to print resolved JSON config without training or writing under assets/"
    echo "     TRAIN_EXTRA_ARGS to forward extra src.train flags"
    exit 2
}

[[ -n "$MODEL" && -n "$METHOD" && -n "$MODE" ]] || usage

case "$MODEL" in
    "codet5"|"plbart"|"qwen15"|"qwen25"|"qwen25-0.5b"|"qwen25-14b") ;;
    *) echo "Invalid model: $MODEL" >&2; exit 2 ;;
esac

is_integer() { [[ "$1" =~ ^[0-9]+$ ]]; }
is_number()  { [[ "$1" =~ ^[0-9]*\.?[0-9]+([eE][-+]?[0-9]+)?$ ]]; }
valid_subset() {
    is_number "$1" && awk -v s="$1" 'BEGIN { exit !(s > 0 && s <= 1) }'
}

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
export RCG_DATASET_SERIAL="${RCG_DATASET_SERIAL:-1}"

A100_CONDA_PYTHON="/data2/shared/apps/conda/envs/dieuvh_phuc_codereview/bin/python"
if [[ -n "${RCG_PYTHON:-}" ]]; then PYTHON_BIN="$RCG_PYTHON"
elif [[ -n "${PYTHON:-}" ]]; then PYTHON_BIN="$PYTHON"
elif [[ -x "$A100_CONDA_PYTHON" ]]; then PYTHON_BIN="$A100_CONDA_PYTHON"
elif command -v python >/dev/null 2>&1; then PYTHON_BIN="python"
else PYTHON_BIN="python3"; fi

EXTRA_ARGS=()
if [[ -n "${TRAIN_EXTRA_ARGS:-}" ]]; then
    # shellcheck disable=SC2206
    EXTRA_ARGS=($TRAIN_EXTRA_ARGS)
fi

DRY_RUN=0; [[ "${TRAIN_DRY_RUN:-0}" == "1" ]] && DRY_RUN=1

BASE_CMD=("$PYTHON_BIN" -m src.train --model "$MODEL" --method "$METHOD")
if (( DRY_RUN )); then
    BASE_CMD+=(--dry-run)
else
    export WANDB_DIR="${WANDB_DIR:-$ROOT/assets/wandb}"
    export HF_HOME="${HF_HOME:-$ROOT/assets/cache/huggingface}"
    LOG_DIR="$ROOT/assets/logs"
    mkdir -p "$WANDB_DIR" "$HF_HOME" "$LOG_DIR"
fi
if (( ${#EXTRA_ARGS[@]} )); then
    BASE_CMD+=("${EXTRA_ARGS[@]}")
fi

run_single() {
    local subset_val="$1"
    local lr_val="$2"
    local cmd=("${BASE_CMD[@]}" --subset "$subset_val" --learning_rate "$lr_val")
    if (( DRY_RUN )); then
        "${cmd[@]}"
        return
    fi
    echo "-----------------------------------------"
    echo "Running single: subset=${subset_val}, lr=${lr_val}"
    printf 'CMD:'; printf ' %q' "${cmd[@]}"; printf '\n'
    local log_file="$LOG_DIR/${MODEL}_${METHOD}_${MODE}_$(date +%Y%m%d_%H%M%S).log"
    echo "LOG: $log_file"
    "${cmd[@]}" 2>&1 | tee "$log_file"
}

run_experiment() {
    local exp_num="$1"
    local subset_val="$2"
    local cmd=("${BASE_CMD[@]}" --experiment_id "$exp_num" --subset "$subset_val")
    if (( DRY_RUN )); then
        "${cmd[@]}"
        return
    fi
    echo "========================================="
    echo "Experiment $exp_num | Model: $MODEL | Method: $METHOD | Subset: $subset_val"
    echo "========================================="
    printf 'CMD:'; printf ' %q' "${cmd[@]}"; printf '\n'
    "${cmd[@]}"
    echo "Experiment $exp_num completed successfully"
}

case "$MODE" in
    sweep)
        START_EXP="${4:-}"
        END_EXP="${5:-}"
        SUBSET="${6:-1}"
        if ! is_integer "$START_EXP" || ! is_integer "$END_EXP"; then
            echo "Error: start_exp and end_exp must be non-negative integers" >&2; exit 2
        fi
        if (( START_EXP > END_EXP )); then
            echo "Error: start_exp ($START_EXP) cannot exceed end_exp ($END_EXP)" >&2; exit 2
        fi
        if ! valid_subset "$SUBSET"; then
            echo "Error: subset must be in (0, 1]" >&2; exit 2
        fi
        (( DRY_RUN )) || echo "Running sweep $START_EXP..$END_EXP on subset=$SUBSET"
        for ((i=START_EXP; i<=END_EXP; i++)); do
            run_experiment "$i" "$SUBSET"
        done
        (( DRY_RUN )) || echo "All experiments ($START_EXP..$END_EXP) completed!"
        ;;
    fixed)
        LR_VAL="${4:-}"
        SUBSET="${5:-1}"
        if ! is_number "$LR_VAL"; then
            echo "Error: learning_rate must be a number (e.g., 5e-5, 0.00005)" >&2; exit 2
        fi
        if ! valid_subset "$SUBSET"; then
            echo "Error: subset must be in (0, 1]" >&2; exit 2
        fi
        run_single "$SUBSET" "$LR_VAL"
        ;;
    *)
        echo "Error: unknown mode '$MODE' (expected 'sweep' or 'fixed')" >&2
        usage
        ;;
esac
