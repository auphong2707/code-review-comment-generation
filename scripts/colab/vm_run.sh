#!/usr/bin/env bash
# One Colab host's share of the revision pool (D-071/D-072). Started detached by the local
# fleet watcher; safe to rerun after any failure or on a fresh VM (every step is idempotent).
#   bash scripts/colab/vm_run.sh <host> <wave>        e.g. kha-1 1, phuc-1 1b
#   RCG_TASKS=105 RCG_SEEDS=1 bash scripts/colab/vm_run.sh <host> dyn   one dispatched task (D-079)
# The repository must sit at the A100's absolute path: ICL identities and checkpoint
# metadata store absolute paths, and the A100 adopts these artifacts on merge (D-074).
# Steps: environment -> HF pull (inputs + results) -> partition -> admission probes -> pool,
# pushing results to HF after every finished task and once at the end.
# Status: .colab/status (state host wave rc time). Exit: pool code, 3 = wave not ready yet,
# 4 = final HF push failed.
set -uo pipefail
HOST="${1:?host}" WAVE="${2:?wave}"
ROOT=/data2/cmdir/home/giangnl/dieuvh/CodeReview/code-review-comment-generation
cd "$ROOT" || exit 2
mkdir -p .colab
STATUS=.colab/status
status() { printf '%s %s %s %s %s\n' "$1" "$HOST" "$WAVE" "${2:--}" "$(date +%s)" > "$STATUS.tmp" && mv "$STATUS.tmp" "$STATUS"; }
log() { printf '%s colab %s/%s: %s\n' "$(date '+%F %T')" "$HOST" "$WAVE" "$*"; }
status running
echo $$ > .colab/pid

export HF_TOKEN="$(cat .hf_token)" HF_HUB_DISABLE_TELEMETRY=1
# Colab hosts are A100 80GB via `colab new --gpu A100 --high-mem` (D-079).
export RCG_TARGET_GPU="${RCG_TARGET_GPU:-a100_80gb}"
# Colab exports MPLBACKEND=module://matplotlib_inline...; the venv has no matplotlib_inline, so
# bert_score (metrics) crashed every ICL task and training pilot after generation.
export MPLBACKEND=Agg
export RCG_ROOT="$ROOT" RCG_A100_ATTENTION=eager RCG_DATASET_SERIAL=1 WANDB_MODE=offline TMPDIR=/tmp
export RCG_RESULTS_ROOT="$ROOT/assets/results/revision-a100-eager" RCG_JUDGE_ROOT="$ROOT/assets/results/a100-eager-judges"
export RCG_PREFLIGHT_ROOT="$ROOT/assets/results/colab-$HOST-preflight"
export RCG_LOG_ROOT="$ROOT/assets/logs/colab/$HOST" RCG_POOL_LOG_ROOT="$ROOT/assets/logs/colab/$HOST/pool"
# common.sh refuses to run outside a scheduler job; the pool keys leases by this ID, so a
# rerun on the same host releases its own stale leases. No squeue here: never reclaim others.
export SLURM_JOB_ID="colab-$HOST" RCG_POOL_ALLOW_LOCAL=1 RCG_POOL_GPUS=0 RCG_POOL_SECONDS=$((30 * 86400))
export RCG_SQUEUE=/bin/false RCG_SACCT=/bin/false
STATE="$RCG_RESULTS_ROOT/.pool"
REL_RESULTS=assets/results/revision-a100-eager REL_JUDGES=assets/results/a100-eager-judges
PUSH=("$REL_RESULTS/*" "$REL_JUDGES/*" "assets/logs/colab/$HOST/*" "assets/results/colab-$HOST-preflight/admissions/*")
fail() { log "$1"; status failed "$2"; exit "$2"; }
# This run's task IDs: the dispatcher's RCG_TASKS ("1,3-5"), else the static partitions.tsv row.
my_tasks() {
    if [[ -n "${RCG_TASKS:-}" ]]; then bash scripts/colab/partition.sh expand "$RCG_TASKS"
    else bash scripts/colab/partition.sh list "$WAVE" "$HOST"; fi
}
TASKS=$(my_tasks) && [[ -n "$TASKS" ]] || fail "bad task list (RCG_TASKS='${RCG_TASKS:-}', wave $WAVE)" 2
# A 14B sweep (104-106 -> qwen25_14b_qlora_0..2) moves between VMs with its recovery checkpoints.
SWEEP_DIRS=()
for id in $TASKS; do
    (( id >= 104 && id <= 106 )) && SWEEP_DIRS+=("$REL_RESULTS/trans_review/sweeps/qwen25_14b_qlora_$(( id - 104 ))/*")
done
mkdir -p "$RCG_LOG_ROOT"

# ---- environment (torch 2.4.1 + requirements.txt pins, as the local codereview env, D-073) ----
# Colab's system Python (3.13) has no torch 2.4.1 wheels: a Python 3.12 venv via uv.
VENV=/content/rcg-venv
export PATH="$VENV/bin:$PATH"
if [[ ! -x "$VENV/bin/python" ]]; then
    command -v uv >/dev/null || pip install -q uv || fail "uv install failed" 2
    uv venv --python 3.12 "$VENV" || fail "Python 3.12 venv failed" 2
fi
if ! python3 - <<'CHECK' 2>/dev/null
import torch, transformers, peft, bitsandbytes, rank_bm25
assert torch.__version__.startswith("2.4.1") and transformers.__version__ == "4.47.0" and peft.__version__ == "0.14.0"
CHECK
then
    log "installing packages into $VENV"
    uv pip install --python "$VENV/bin/python" -q torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121 ||
        fail "torch install failed" 2
    grep -v -E '^(torch|deepspeed)==' requirements.txt > /tmp/rcg-requirements.txt
    uv pip install --python "$VENV/bin/python" -q -r /tmp/rcg-requirements.txt || fail "requirements install failed" 2
fi
export RCG_PYTHON="$(command -v python3)"
python3 -c 'from tools.a100_preflight import require_gpu; print("GPU:", require_gpu())' || fail "GPU does not match RCG_TARGET_GPU=$RCG_TARGET_GPU" 2

# ---- inputs and results from HF (only missing files; no weights or checkpoints) ----
python3 scripts/colab/hf_sync.py pull --include "assets/data/Trans_Review/*" "assets/data/Code_Review/*" \
    "assets/models/llm-as-judge/table-results/inputs/*" "$REL_RESULTS/*" "$REL_JUDGES/*" || fail "HF pull failed" 2
needs_judges=0
for id in $TASKS; do
    (( id >= 110 )) && needs_judges=1
done
if (( needs_judges )); then bash scripts/pool/fetch_judge_models.sh || fail "judge model download failed" 2; fi
# llama-legacy shards (159-176) score the paper's legacy outputs: their JSONs only (D-079; weights never pulled)
for id in $TASKS; do
    if (( id >= 159 && id <= 176 )); then
        python3 scripts/colab/hf_sync.py pull --include "assets/models/review-code-generation/*" \
            "assets/models/review-code-generation-code-changes/*" || fail "legacy judge input pull failed" 2
        break
    fi
done

# ---- wave 1b: the official 14B run needs the complete sweep bracket here ----
[[ "$WAVE" != 1b ]] || python3 scripts/colab/hf_sync.py pull --include "$REL_RESULTS/trans_review/sweeps/qwen25_14b_qlora_*" \
    --allow-checkpoints || fail "HF sweep pull failed" 2
if [[ "$WAVE" == 1b ]] && ! python3 tools/select_sweep_lr.py --sweep-root "$RCG_RESULTS_ROOT/trans_review/sweeps" \
        --stem qwen25_14b_qlora --quiet --require-complete >/dev/null 2>&1; then
    log "sweep bracket incomplete here; waiting"; status waiting 3; exit 3
fi

# ---- a migrating ICL task resumes from the prediction journal its previous VM pushed ----
# One <out>.progress.tar per task on HF (not thousands of row files). Rows are atomic and bound to
# the run fingerprint (PredictionJournal), so extracting without overwriting local rows is a safe union.
ICL_OUTS=()
labels=$(for id in $TASKS; do bash scripts/pool/chunks.sh | awk -F '\t' -v i="$id" '$1 == i && $4 ~ /^c_/ {print $4}'; done)
if [[ -n "$labels" ]]; then
    while read -r _ out; do ICL_OUTS+=("${out#"$ROOT"/}"); done < <(python3 scripts/colab/icl_output.py "$RCG_RESULTS_ROOT" $labels)
fi
for out in "${ICL_OUTS[@]}"; do
    python3 scripts/colab/hf_sync.py pull --include "$out.progress.tar" >/dev/null 2>&1 || true
    if [[ -s "$out.progress.tar" ]]; then
        tar -xf "$out.progress.tar" -C "$(dirname "$out")" --skip-old-files &&
            log "resumed $(ls "$out.progress" | grep -c '^row-') journal rows of $(basename "$out") from HF"
    fi
done
push_journals() {   # pack each running ICL journal into one file and push it
    local out rc=0
    for out in "${ICL_OUTS[@]}"; do
        [[ -d "$out.progress" ]] || continue
        tar -cf "$out.progress.tar.tmp" -C "$(dirname "$out")" "$(basename "$out").progress" &&
            mv -f "$out.progress.tar.tmp" "$out.progress.tar" &&
            python3 scripts/colab/hf_sync.py push --include "$out.progress.tar" || rc=1
    done
    return $rc
}

# ---- a migrating 14B sweep resumes from the checkpoints its previous VM pushed ----
if (( ${#SWEEP_DIRS[@]} )); then
    python3 scripts/colab/hf_sync.py pull --include "${SWEEP_DIRS[@]}" --allow-checkpoints || fail "HF sweep checkpoint pull failed" 2
fi

# ---- partition; failed tasks get two more attempts across reruns ----
if [[ -n "${RCG_TASKS:-}" ]]; then
    # A dispatched task always runs here: a done marker left by an earlier run on this VM would
    # make the pool skip it and report success without work (pool_deps seeds are re-applied).
    for id in $TASKS; do rm -f "$STATE/done/$id"; done
    bash scripts/colab/partition.sh apply-ids "$RCG_TASKS" "${RCG_SEEDS:--}" "$HOST" "$STATE" || fail "partition failed" 2
else
    bash scripts/colab/partition.sh apply "$WAVE" "$HOST" "$STATE" || fail "partition failed" 2
fi
mkdir -p .colab/attempts "$STATE/failed"
for f in "$STATE"/failed/*; do
    [[ -e "$f" ]] || continue
    id=$(basename "$f"); n=$(( $(cat ".colab/attempts/$id" 2>/dev/null || echo 0) + 1 ))
    if (( n <= 2 )); then echo "$n" > ".colab/attempts/$id"; mv "$f" "$STATE/failed-$id-retry$n"; log "retry $id ($n/2)"; fi
done

# ---- admission probes for this host's training/ICL configurations (own environment) ----
# Batch sizes as in scripts/slurm/common.sh (eager): they are part of each admission.
declare -A GEN_BS=([codet5]=32 [plbart]=32 [qwen25-0.5b]=64 [qwen25]=16 [qwen15]=8 [qwen25-14b]=16)
declare -A ICL_BS=([qwen25-0.5b]=16 [qwen25]=8 [qwen15]=4)
probes=()
mine=" $(tr '\n' ' ' <<< "$TASKS") "
while IFS=$'\t' read -r id _ admission; do
    [[ "$mine" == *" $id "* ]] || continue
    case "$admission" in
        train_*_trans_review)
            a="${admission#train_}"; a="${a%_trans_review}"; model="${a%_*}"; method="${a##*_}"
            label="probe_tr_${model}_${method}"; [[ "$model" != qwen25-14b ]] || label=probe_14b_qlora_trans_review
            python3 tools/a100_preflight.py --model "$model" --method "$method" --dataset trans_review \
                --gen-batch-size "${GEN_BS[$model]}" --attn-implementation eager --out-root "$RCG_PREFLIGHT_ROOT" \
                --check >/dev/null 2>&1 || probes+=("$label") ;;
        icl_*_2048)
            model="${admission#icl_}"; model="${model%_2048}"
            python3 tools/a100_inference_probe.py --kind icl --model "$model" --batch-size "${ICL_BS[$model]}" \
                --attn-implementation eager --out-root "$RCG_PREFLIGHT_ROOT" --check >/dev/null 2>&1 ||
                probes+=("probe_icl_$model") ;;
    esac
done < <(bash scripts/pool/pool_deps.sh)
if (( ${#probes[@]} )); then
    only=$(printf '%s\n' "${probes[@]}" | sort -u | paste -sd '|')
    log "admission probes: $only"
    ONLY="^($only)\$" bash scripts/slurm/00_07_infrastructure.sbatch
    rc=$?; (( rc == 0 || rc == 75 )) || fail "admission probes failed ($rc)" 2
fi

# ---- pool, with an HF push after every finished task ----
# A 14B sweep also carries its checkpoints (LR selection needs trainer_state.json and a valid
# checkpoint on whichever host runs 107; a replacement VM resumes from them): public dataset,
# user decisions D-075/D-079. Only this host's own sweep dirs, pruned of rotated checkpoints.
push_sweeps() { (( ${#SWEEP_DIRS[@]} == 0 )) ||
    python3 scripts/colab/hf_sync.py push --include "${SWEEP_DIRS[@]}" --allow-checkpoints --prune-checkpoints; }
push() { python3 scripts/colab/hf_sync.py push --include "${PUSH[@]}" && push_sweeps; }
# Files pulled at start are not ours to push back (a newer HF copy may exist by then): every push
# below uploads only files modified after this point (RCG_PUSH_NEWER_THAN, hf_sync.py).
touch .colab/pulled; export RCG_PUSH_NEWER_THAN="$(stat -c %Y .colab/pulled)"
bash scripts/pool/pool.sh &
POOL=$!
# This runner exiting (killed, VM session dropped) takes its pool and tasks with it, so a
# relaunched runner never finds a live orphan training on the same GPU and run dir.
# TERM makes the pool checkpoint (USR1) and stop its tasks, setsid children included (pool.sh).
trap 'kill -TERM "$POOL" 2>/dev/null && wait "$POOL" 2>/dev/null' EXIT
last=$(ls "$STATE/done" | wc -l)
ckpt_pushed=$(date +%s) journal_pushed=$(date +%s)
while kill -0 "$POOL" 2>/dev/null; do
    sleep 60
    if (( ${#ICL_OUTS[@]} && $(date +%s) - journal_pushed >= ${RCG_JOURNAL_PUSH_EVERY:-600} )); then
        push_journals >> "$RCG_LOG_ROOT/hf-push.log" 2>&1 && journal_pushed=$(date +%s) || log "journal push failed; retrying next check"
    fi
    if (( ${#SWEEP_DIRS[@]} && $(date +%s) - ckpt_pushed >= ${RCG_CKPT_PUSH_EVERY:-1800} )); then
        log "pushing sweep checkpoints"
        push_sweeps >> "$RCG_LOG_ROOT/hf-push.log" 2>&1 && ckpt_pushed=$(date +%s) || log "checkpoint push failed; retrying next check"
    fi
    n=$(ls "$STATE/done" | wc -l)
    if (( n != last )); then
        log "done markers $last -> $n: pushing"
        if push >> "$RCG_LOG_ROOT/hf-push.log" 2>&1; then last=$n; else log "push failed; retrying at the next check"; fi
    fi
done
wait "$POOL"; pool_rc=$?
log "pool exit $pool_rc; final push"
push_rc=1
for attempt in 1 2 3; do
    push >> "$RCG_LOG_ROOT/hf-push.log" 2>&1 && { push_rc=0; break; }
    sleep 120
done
(( push_rc == 0 )) || fail "final HF push failed" 4
if (( pool_rc == 0 )); then   # every task of this run must really be done (not left external)
    for id in $TASKS; do
        [[ -e "$STATE/done/$id" ]] || { log "task $id has no done marker after the pool"; pool_rc=1; }
    done
fi
if (( pool_rc == 0 )); then status done 0; else status failed "$pool_rc"; fi
exit "$pool_rc"
