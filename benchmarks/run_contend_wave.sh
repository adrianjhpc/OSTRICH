#!/bin/bash
#SBATCH --ntasks-per-node=48
#SBATCH --exclusive
#SBATCH --nvram-options=1LM:1000
#SBATCH --time=00:45:00

set -euo pipefail




DEFAULT_POOL="tutorial"
BASE="${OSTRICH_HOME:-$PWD}"
export PYTHONPATH="$BASE/src:${PYTHONPATH:-}"

BE="${CONTEND_BACKEND:?}"; K="${CONTEND_JOBS:?}"; NPJ="${CONTEND_NODES_PER_JOB:?}"
RUN_DIR="${CONTEND_RUN_DIR:?}"; CORES="${OSTRICH_CORES_PER_NODE:-48}"
NT="${CONTEND_N_TIME:-720}"; ST="${CONTEND_SLAB_T:-40}"; NF="${CONTEND_N_FREQ:-8}"
NY="${CONTEND_NY:-3584}"; NX="${CONTEND_NX:-3584}"
W_RPN="${CONTEND_WRITE_RPN:-4}"; R_RPN="${CONTEND_READ_RPN:-4}"
W_W="${CONTEND_WRITE_WORKERS:-2}"; R_W="${CONTEND_READ_WORKERS:-7}"
POOL="${DAOS_POOL:-$DEFAULT_POOL}"; TAG="${CONTEND_TAG:-${SLURM_JOB_ID:-0}}"
STRIPE="${CONTEND_LUSTRE_STRIPE:-1}"; SSIZE="${CONTEND_LUSTRE_STRIPE_SIZE:-1M}"
SHARD="${CONTEND_ZARR_SHARDS:-0}"; DROP="${CONTEND_DROP_CACHE:-1}"
ZROOT="${CONTEND_ZARR_ROOT:-/newlust/$USER/ostrich_contend/${TAG}_${BE}_K${K}}"

mkdir -p "$RUN_DIR"
mapfile -t HOSTS < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
(( ${#HOSTS[@]} < K * NPJ )) && { echo "[ERROR] Got ${#HOSTS[@]} hosts, need $((K*NPJ))" >&2; exit 1; }

declare -a BEAM_HOSTS BEAM_HEAD BEAM_CONTS BEAM_ZDIRS
for ((b=0; b<K; b++)); do
    slice=("${HOSTS[@]:$((b * NPJ)):NPJ}")
    BEAM_HOSTS[$b]=$(IFS=,; echo "${slice[*]}")
    BEAM_HEAD[$b]="${slice[0]}"
    BEAM_CONTS[$b]="ostrich_c_${BE//-/_}_K${K}_b${b}_${TAG}"
    BEAM_ZDIRS[$b]="$ZROOT/b${b}"
done

CLEANED=0
cleanup() {
    (( CLEANED == 1 )) && return
    for ((b=0; b<K; b++)); do
        if [[ "$BE" == *daos* ]]; then daos cont destroy "$POOL" "${BEAM_CONTS[$b]}" --force >/dev/null 2>&1 || true
        else rm -rf "${BEAM_ZDIRS[$b]}" >/dev/null 2>&1 || true; fi
    done
    [[ "$BE" != *daos* ]] && rmdir "$ZROOT" 2>/dev/null || true
}
trap cleanup EXIT
now_s() { date +%s.%3N; }

echo "[CONTEND ] backend=$BE k=$K npj=$NPJ total_nodes=$((K*NPJ)) n_time=$NT slab_t=$ST stripe=$STRIPE ssize=$SSIZE shard=$SHARD drop=$DROP oclass=${RAW_DAOS_OCLASS:-S1} inflight=${RAW_WRITE_INFLIGHT:-4} job=${SLURM_JOB_ID:-0}"

for ((b=0; b<K; b++)); do
    if [[ "$BE" == *daos* ]]; then
        daos cont create "$POOL" "${BEAM_CONTS[$b]}" --type=POSIX >/dev/null
    else
        rm -rf "${BEAM_ZDIRS[$b]}" && mkdir -p "${BEAM_ZDIRS[$b]}"
        command -v lfs >/dev/null 2>&1 && lfs setstripe -c "$STRIPE" -S "$SSIZE" "${BEAM_ZDIRS[$b]}" || true
    fi
done

TH=(env PYTHONPATH="$BASE/src:${PYTHONPATH:-}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1)
EXTRA=(); [[ "$SHARD" == "1" ]] && EXTRA+=(--shard-slab)

run_wave() {
    local phase="$1" rpn="$2" wt0=$(now_s) pids=()
    for ((b=0; b<K; b++)); do
        (
            local bt0=$(now_s) sa=()
            if [[ "$BE" == *daos* ]]; then sa=(--pool "$POOL" --cont "${BEAM_CONTS[$b]}" --prefix "c_${BE//-/_}_b${b}")
            else sa=(--zarr-path "${BEAM_ZDIRS[$b]}/cube.zarr"); fi
            srun --exclusive -N "$NPJ" -w "${BEAM_HOSTS[$b]}" -n $((NPJ * rpn)) --ntasks-per-node="$rpn" --cpu-bind=none \
                "${TH[@]}" python3 "$BASE/benchmarks/bench_io_micro.py" \
                --backend "$BE" "${sa[@]}" --phase "$phase" --n-time "$NT" --slab-t "$ST" \
                --n-freq "$NF" --ny "$NY" --nx "$NX" --write-workers "$W_W" --read-workers "$R_W" ${EXTRA[@]+"${EXTRA[@]}"} \
                > "$RUN_DIR/beam${b}_${phase}.out" 2>&1
            echo "[CONTEND_BEAM] wave=$phase beam=$b hosts=${BEAM_HOSTS[$b]} start_ts=$bt0 end_ts=$(now_s)"
        ) &
        pids+=($!)
    done
    local fail=0; for p in "${pids[@]}"; do wait "$p" || fail=1; done
    echo "[CONTEND_WAVE] wave=$phase backend=$BE k=$K start_ts=$wt0 end_ts=$(now_s) fail=$fail"
    return $fail
}

run_wave write "$W_RPN"

if [[ "$BE" == "zarr-lustre" && "$DROP" == "1" ]]; then
    et0=$(now_s); epids=()
    for ((b=0; b<K; b++)); do
        srun --exclusive -N "$NPJ" -w "${BEAM_HOSTS[$b]}" -n $((NPJ * 4)) --ntasks-per-node=4 --cpu-bind=none \
            python3 -c '
import os, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from mpi4py import MPI
comm = MPI.COMM_WORLD
nc = comm.Split_type(MPI.COMM_TYPE_SHARED)
nr, ns = nc.Get_rank(), nc.Get_size()
if nr == 0: os.sync()
nc.Barrier(); comm.Barrier()
zp = Path(sys.argv[1])
files = comm.bcast([str(p) for p in zp.rglob("*") if p.is_file()] if comm.Get_rank() == 0 else None, root=0)
def _ev(fp):
    fd = os.open(fp, os.O_RDONLY)
    try: os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally: os.close(fd)
with ThreadPoolExecutor(max_workers=8) as ex: list(ex.map(_ev, files[nr::ns]))
nc.Free(); comm.Barrier()
' "${BEAM_ZDIRS[$b]}/cube.zarr" &
        epids+=($!)
    done
    for p in "${epids[@]}"; do wait "$p"; done
    echo "[CONTEND_EVICT] backend=$BE k=$K start_ts=$et0 end_ts=$(now_s)"
fi

run_wave read "$R_RPN"

tt0=$(now_s); tpids=()
for ((b=0; b<K; b++)); do
    (
        bt0=$(now_s)
        if [[ "$BE" == *daos* ]]; then
            srun --exclusive -N 1 -w "${BEAM_HEAD[$b]}" -n 1 daos cont destroy "$POOL" "${BEAM_CONTS[$b]}" --force >/dev/null || true
        else
            srun --exclusive -N 1 -w "${BEAM_HEAD[$b]}" -n 1 rm -rf "${BEAM_ZDIRS[$b]}" || true
        fi
        echo "[CONTEND_BEAM] wave=cleanup beam=$b hosts=${BEAM_HEAD[$b]} start_ts=$bt0 end_ts=$(now_s)"
    ) &
    tpids+=($!)
done
for p in "${tpids[@]}"; do wait "$p"; done
[[ "$BE" != *daos* ]] && rmdir "$ZROOT" 2>/dev/null || true
CLEANED=1
echo "[CONTEND_WAVE] wave=cleanup backend=$BE k=$K start_ts=$tt0 end_ts=$(now_s) fail=0"
