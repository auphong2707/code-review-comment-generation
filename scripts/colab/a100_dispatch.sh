#!/usr/bin/env bash
# Server side of the dynamic dispatcher (D-079): run on the A100 login node by the local
# Colab dispatcher (scripts/ai/colab_fleet.sh) over ssh. Bash only, no GPU.
#   a100_dispatch.sh snapshot        pool state: done/lease/external/failed IDs, job IDs, stop, last exit
#   a100_dispatch.sh claim <id>...   hand IDs to Colab hosts -> "<id> CLAIMED|BUSY|DONE" per ID
#   a100_dispatch.sh merge <id>      pull <id>'s outputs from HF, then give the task back to this pool
#                                    (remove external/<id>; the pool re-enters it with --skip-if-complete)
# Claim handshake with pool.sh: we write external/<id>, wait out the NFS directory cache (the pool
# runs on a compute node; RCG_DISPATCH_SETTLE seconds, default 90 > acdirmax 60), then look for a
# lease or done marker. The pool sees external/<id> at its next cycle and never leases it after that;
# a lease it took before is visible to us after the wait, and we back off.
# RCG_POOL_STATE overrides the state dir; RCG_DISPATCH_NO_HF=1 skips the download (mock checks).
set -uo pipefail
cd "${RCG_ROOT:-$(dirname "${BASH_SOURCE[0]}")/../..}" || exit 2
REL_RESULTS=assets/results/revision-a100-eager REL_JUDGES=assets/results/a100-eager-judges
STATE="${RCG_POOL_STATE:-$REL_RESULTS/.pool}"
mkdir -p "$STATE"/{done,lease,external,failed}
listed() { ls "$STATE/$1" 2>/dev/null | grep -qx "$2"; }   # listing defeats NFS negative caching

hf_python() {
    local venv="${HF_VENV:-$HOME/.cache/rcg-hf-cli}"
    if [[ -x "$venv/bin/python" ]]; then echo "$venv/bin/python -I"; else echo "${RCG_PYTHON:-python3} -I"; fi
}
hf_token() {   # environment first, then .env; never printed
    [[ -n "${HF_TOKEN:-}" ]] && { printf '%s' "$HF_TOKEN"; return; }
    grep -E '^(export +)?HF_TOKEN=' .env 2>/dev/null | tail -1 | cut -d= -f2- | sed -E 's/[[:space:]]+#.*$//' | tr -d "\"' "
}

case "${1:-}" in
    snapshot)
        for d in done lease external failed; do echo "$d $(ls "$STATE/$d" 2>/dev/null | tr '\n' ' ')"; done
        echo "jobs $(${RCG_SQUEUE:-squeue} -u "$(id -un)" -n dieuvh_phuc_codereview -h -o %i 2>/dev/null | tr '\n' ' ')"
        echo "stop $([[ -e "$STATE/stop" ]] && echo 1 || echo 0)"
        echo "last $(cut -d' ' -f1 "$STATE/last_exit" 2>/dev/null)"
        echo END ;;
    claim)
        shift; (( $# )) || { echo "claim needs IDs" >&2; exit 2; }
        declare -A verdict=()
        for id in "$@"; do
            if listed done "$id" || listed lease "$id"; then verdict[$id]=BUSY; listed done "$id" && verdict[$id]=DONE
            else touch "$STATE/external/$id"; fi
        done
        sleep "${RCG_DISPATCH_SETTLE:-90}"
        for id in "$@"; do
            if [[ -z "${verdict[$id]:-}" ]]; then
                if listed done "$id"; then verdict[$id]=DONE; elif listed lease "$id"; then verdict[$id]=BUSY; else verdict[$id]=CLAIMED; fi
                [[ "${verdict[$id]}" == CLAIMED ]] || rm -f "$STATE/external/$id"
            fi
            echo "$id ${verdict[$id]}"
        done ;;
    merge)
        id="${2:?id}"
        if [[ "${RCG_DISPATCH_NO_HF:-0}" != 1 ]]; then
            token=$(hf_token); [[ -n "$token" ]] || { echo "FAILED HF_TOKEN missing"; exit 1; }
            py=$(hf_python)
            HF_TOKEN="$token" $py scripts/colab/hf_sync.py pull --include "$REL_RESULTS/*" "$REL_JUDGES/*" "assets/logs/colab/*" ||
                { echo "FAILED results pull"; exit 1; }
            if (( id >= 104 && id <= 106 )); then   # a sweep: LR selection (107) needs its checkpoints here
                HF_TOKEN="$token" $py scripts/colab/hf_sync.py pull --allow-checkpoints \
                    --include "$REL_RESULTS/trans_review/sweeps/qwen25_14b_qlora_$(( id - 104 ))/*" ||
                    { echo "FAILED sweep checkpoint pull"; exit 1; }
            fi
        fi
        rm -f "$STATE/failed/$id"     # an earlier failure here must not block the re-entry
        rm -f "$STATE/external/$id"
        echo MERGED ;;
    *) sed -n '2,10p' "$0" >&2; exit 2 ;;
esac
