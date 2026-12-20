#!/usr/bin/env bash
# One pool task (RCG_POOL_CHUNK = its inventory ID from chunks.sh), started by pool.sh with
# one visible GPU on A100-vast. Runs inside the pool allocation and shares its deadline.
set -euo pipefail
(( $# == 0 )) || { echo "Usage: $0" >&2; exit 2; }
export RCG_ROOT="${RCG_ROOT:?Set RCG_ROOT (pool.sh exports it)}"
cd "$RCG_ROOT"
[[ "${RCG_POOL_CHUNK:-}" =~ ^[1-9][0-9]*$ ]] || { echo "Set RCG_POOL_CHUNK to a listed chunk ID" >&2; exit 2; }
for key in RCG_POOL_STEP ONLY SKIP RUN_P0 RUN_P1 RUN_P2 SEEDS RCG_PROBES \
           RUN_GALORE RUN_14B_LORA ICL_14B A_7B_METHODS J_REQUIRE_PHASES RUN_REVISION RUN_LEGACY RUN_QWEN RUN_LLAMA \
           RCG_A_RUN_P0 RCG_A_RUN_P1 RCG_A_RUN_P2 RCG_A_SEEDS \
           RCG_B_RUN_P0 RCG_B_RUN_P1 RCG_B_RUN_P2 RCG_B_SEEDS \
           RCG_C_RUN_P0 RCG_C_RUN_P1 RCG_C_RUN_P2 RCG_C_SEEDS \
           RCG_D_RUN_P0 RCG_D_RUN_P1 RCG_D_RUN_P2 RCG_D_SEEDS; do
    [[ -z "${!key:-}" ]] || { echo "Unset $key for a default-scope chunk" >&2; exit 2; }
done
inventory=$(bash scripts/pool/chunks.sh)
row=$(awk -F '\t' -v id="$RCG_POOL_CHUNK" '$1 == id' <<< "$inventory")
[[ -n "$row" ]] || { echo "Unknown chunk $RCG_POOL_CHUNK" >&2; exit 2; }
IFS=$'\t' read -r id RCG_CHUNK_KIND RCG_CHUNK_PHASE RCG_CHUNK_ITEM <<< "$row"
export RCG_CHUNK_KIND RCG_CHUNK_PHASE RCG_CHUNK_ITEM
echo "Pool task $id: $RCG_CHUNK_KIND $RCG_CHUNK_PHASE $RCG_CHUNK_ITEM"
case "$RCG_CHUNK_KIND" in
    phase) phase="$RCG_CHUNK_PHASE" ;;
    step) export RCG_POOL_STEP="$RCG_CHUNK_ITEM"; phase="$RCG_CHUNK_PHASE" ;;
    *) phase=split_work ;;
esac
script="scripts/campaigns/$phase.sh"
[[ "$phase" != split_work ]] || script=scripts/pool/split_work.sh
exec bash "$script"
