#!/usr/bin/env bash
# Longest-first launch order for the 226-task inventory (dynamic dispatch, D-079). Bash only.
#   priority.sh        one task ID per line, highest priority first
# The A100 pool reads it from $STATE/priority (pool.sh) and the local Colab dispatcher uses it,
# so every GPU takes the critical path first and the long tasks before the short ones:
#   gates/prepare/summaries (CPU, run the moment their inputs exist) -> 14B sweeps -> 14B official
#   -> ICL by model and shot count, longest first -> llama judge shards -> qwen judge shards.
# Ties keep inventory (ID) order. Dependencies are still enforced by the pool.
set -euo pipefail
cd "${RCG_ROOT:-$(dirname "${BASH_SOURCE[0]}")/../..}"
bash scripts/pool/chunks.sh | awk -F '\t' '
    function shots(label) {
        if (label ~ /_10shot/) return 0
        if (label ~ /_5shot/) return 1
        if (label ~ /_3shot/) return 2
        return 3
    }
    {
        id = $1; kind = $2; phase = $3; item = $4; rank = 90
        if (kind == "gate" || kind == "prepare" || kind == "summary") rank = 0
        else if (item ~ /_qlora_sweep_lr[0-9]+$/) rank = 10
        else if (item ~ /_qlora_official$/) rank = 11
        else if (item ~ /^c_qwen15_/) rank = 20 + shots(item)      # ~35-85 min each
        else if (item ~ /^c_qwen25_/) rank = 30 + shots(item)      # ~17-42 min each
        else if (kind == "judge" && phase ~ /^llama/) rank = 40
        else if (kind == "judge") rank = 50
        printf "%02d %03d %s\n", rank, id, id
    }' | sort | awk '{print $3}'
