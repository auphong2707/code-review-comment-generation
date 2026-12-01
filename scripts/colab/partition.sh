#!/usr/bin/env bash
# Static pool partition across hosts (scripts/colab/partitions.tsv). Bash only.
#   partition.sh list  <wave> <host>           IDs the host runs in that wave
#   partition.sh seeds <wave> <host>           prerequisite IDs finished on other hosts
#   partition.sh apply <wave> <host> <state>   external markers for every other ID + seeded done markers
#   partition.sh apply-ids <tasks> <seeds> <host> <state>   the same for explicit ID lists (dispatcher)
#   partition.sh expand <ids>                  "1,3-5" -> one ID per line ("-" -> none); exit 2 if malformed
#   partition.sh unmark <state>                remove all external markers (merge on the a100)
#   partition.sh check                         every wave: no overlap, prerequisites covered
# The pool (scripts/pool/pool.sh) never launches a task with $STATE/external/<id>.
set -euo pipefail
cd "${RCG_ROOT:-$(dirname "${BASH_SOURCE[0]}")/../..}"
TABLE="${RCG_PARTITIONS:-scripts/colab/partitions.tsv}"
usage() { sed -n '3,10p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }
expand() {   # "1,3-5" -> one ID per line; "-" -> nothing
    local part
    [[ "$1" == - ]] && return 0
    IFS=, read -ra parts <<< "$1"
    for part in "${parts[@]}"; do
        if [[ "$part" =~ ^([0-9]+)-([0-9]+)$ ]]; then seq "${BASH_REMATCH[1]}" "${BASH_REMATCH[2]}"
        elif [[ "$part" =~ ^[0-9]+$ ]]; then echo "$part"
        else echo "Bad ID range '$part' in $TABLE" >&2; exit 2; fi
    done
}
row() {   # row <wave> <host> -> "tasks<TAB>seeds"
    local out; out=$(awk -F '\t' -v w="$1" -v h="$2" '$1 !~ /^#/ && $1 == w && $2 == h {print $3 "\t" $4}' "$TABLE")
    [[ -n "$out" && $(wc -l <<< "$out") == 1 ]] || { echo "No single row for wave '$1' host '$2' in $TABLE" >&2; exit 2; }
    printf '%s\n' "$out"
}
# Command substitution hides `exit`: callers capture into a variable and check the status.
tasks_of() { local r; r=$(row "$1" "$2") || exit 2; expand "$(cut -f1 <<< "$r")"; }
seeds_of() { local r; r=$(row "$1" "$2") || exit 2; expand "$(cut -f2 <<< "$r")"; }

apply_sets() {   # apply_sets <label> <host> <state> <task ids> <seed ids>
    local label="$1" host="$2" state="$3" id n=0
    declare -A mine=() seed=()
    [[ -n "$4" ]] || { echo "$label host $host has no tasks" >&2; exit 2; }
    # Applying rewrites every external marker: a VM-local state only, never the A100's (D-079).
    [[ ! -e "$state/wait_external" ]] || { echo "$state is a dispatch host state (wait_external): refusing" >&2; exit 2; }
    mkdir -p "$state/external" "$state/done"
    for id in $4; do mine[$id]=1; done
    for id in $5; do seed[$id]=1; done
    rm -f "$state"/external/*
    for id in $(bash scripts/pool/chunks.sh | cut -f1); do
        [[ -n "${mine[$id]:-}" ]] && continue
        [[ -e "$state/done/$id" ]] && continue
        if [[ -n "${seed[$id]:-}" ]]; then
            printf 'external-%s %s seeded-by-partition\n' "$host" "$(date +%s)" > "$state/done/$id"
        else touch "$state/external/$id"; n=$((n + 1)); fi
    done
    echo "partition $label host $host: ${#mine[@]} task(s) here, ${#seed[@]} seeded, $n external"
}

cmd="${1:-}"; shift || true
case "$cmd" in
    list) (( $# == 2 )) || usage; ids=$(tasks_of "$1" "$2") || exit 2; printf '%s\n' "$ids" ;;
    seeds) (( $# == 2 )) || usage; ids=$(seeds_of "$1" "$2") || exit 2; [[ -z "$ids" ]] || printf '%s\n' "$ids" ;;
    apply)
        (( $# == 3 )) || usage
        mine_ids=$(tasks_of "$1" "$2") || exit 2; seed_ids=$(seeds_of "$1" "$2") || exit 2
        apply_sets "wave $1" "$2" "$3" "$mine_ids" "$seed_ids" ;;
    expand) (( $# == 1 )) || usage; ids=$(expand "$1") || exit 2; [[ -z "$ids" ]] || printf '%s\n' "$ids" ;;
    apply-ids)   # dynamic dispatch: explicit task and seed lists ("1,3-5" or "-")
        (( $# == 4 )) || usage
        mine_ids=$(expand "$1") || exit 2; seed_ids=$(expand "$2") || exit 2
        apply_sets "dynamic" "$3" "$4" "$mine_ids" "$seed_ids" ;;
    unmark) (( $# == 1 )) || usage; rm -f "$1"/external/*; echo "external markers removed from $1" ;;
    check)
        deps=$(bash scripts/pool/pool_deps.sh)
        bad=0
        for wave in $(awk -F '\t' '$1 !~ /^#/ && NF {print $1}' "$TABLE" | sort -u); do
            declare -A owner=()
            for host in $(awk -F '\t' -v w="$wave" '$1 == w {print $2}' "$TABLE"); do
                declare -A here=() seeded=()
                ids=$(tasks_of "$wave" "$host") || exit 2
                for id in $ids; do
                    [[ -z "${owner[$id]:-}" ]] || { echo "wave $wave: task $id on both ${owner[$id]} and $host"; bad=1; }
                    owner[$id]="$host"; here[$id]=1
                done
                ids=$(seeds_of "$wave" "$host") || exit 2
                for id in $ids; do seeded[$id]=1; done
                for id in "${!here[@]}"; do
                    dl=$(awk -F '\t' -v i="$id" '$1 == i {print $2}' <<< "$deps")
                    IFS=, read -ra dl <<< "$dl"
                    for d in "${dl[@]}"; do
                        [[ -n "${here[$d]:-}" || -n "${seeded[$d]:-}" || "$host" == a100 ]] && continue
                        echo "wave $wave host $host: task $id needs $d (neither in the partition nor seeded)"; bad=1
                    done
                done
                unset here seeded
            done
            unset owner
        done
        (( bad == 0 )) && echo "partitions OK: $(awk -F '\t' '$1 !~ /^#/ && NF' "$TABLE" | wc -l) rows"
        exit "$bad" ;;
    *) usage ;;
esac
