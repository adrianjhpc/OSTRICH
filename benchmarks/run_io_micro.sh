#!/bin/bash
#SBATCH --ntasks-per-node=48
#SBATCH --exclusive
#SBATCH --nvram-options=1LM:1000
#SBATCH --time=00:45:00

set -euo pipefail




DEFAULT_POOL="tutorial"
BASE="${OSTRICH_HOME:-$PWD}"
export PYTHONPATH="$BASE/src:${PYTHONPATH:-}"

BE="${MICRO_BACKEND:?}"; NODES="${SLURM_NNODES:-8}"; CORES="${OSTRICH_CORES_PER_NODE:-48}"
NT="${MICRO_N_TIME:-1800}"; ST="${MICRO_SLAB_T:-40}"; NF="${MICRO_N_FREQ:-8}"
NY="${MICRO_NY:-3584}"; NX="${MICRO_NX:-3584}"; PH="${MICRO_PHASE:-all}"
W_RPN="${MICRO_WRITE_RPN:-4}"; R_RPN="${MICRO_READ_RPN:-4}"
W_W="${MICRO_WRITE_WORKERS:-1}"; R_W="${MICRO_READ_WORKERS:-7}"
POOL="${DAOS_POOL:-$DEFAULT_POOL}"; CONT="${MICRO_CONT:-ostrich_m_${BE//-/_}_${SLURM_JOB_ID:-0}}"
ZDIR="${MICRO_ZARR_DIR:-/newlust/$USER/ostrich_micro/$CONT}"; ZP="$ZDIR/cube.zarr"
STRIPE="${MICRO_LUSTRE_STRIPE:-1}"; SSIZE="${MICRO_LUSTRE_STRIPE_SIZE:-1M}"
MDTS="${MICRO_LUSTRE_MDTS:-1}"; SHARD="${MICRO_ZARR_SHARDS:-0}"; DROP="${MICRO_DROP_CACHE:-1}"

cleanup() {
    [[ "${MICRO_KEEP_CUBE:-0}" == "1" ]] && return
    local tc0=$(date +%s)
    if [[ "$BE" == *daos* ]]; then daos cont destroy "$POOL" "$CONT" --force || true
    else rm -rf "$ZDIR" || true; fi
    echo "[MICRO_CLEANUP] backend=$BE teardown_s=$(( $(date +%s) - tc0 ))"
}
trap cleanup EXIT

echo "[MICRO ] backend=$BE nodes=$NODES n_time=$NT slab_t=$ST shape=${NT}x${NF}x${NY}x${NX} phase=$PH stripe=$STRIPE ssize=$SSIZE mdts=$MDTS shard=$SHARD drop=$DROP oclass=${RAW_DAOS_OCLASS:-S1} inflight=${RAW_WRITE_INFLIGHT:-4} job=${SLURM_JOB_ID:-0}"
if [[ "$BE" == *daos* ]]; then
    [[ "$PH" == "all" || "$PH" == "write" ]] && daos cont create "$POOL" "$CONT" --type=POSIX
    SA=(--pool "$POOL" --cont "$CONT" --prefix "micro_${BE//-/_}")
else
    if [[ "$PH" == "all" || "$PH" == "write" ]]; then
        rm -rf "$ZDIR" && mkdir -p "$ZDIR"
        if command -v lfs >/dev/null 2>&1; then
            [[ "$MDTS" -gt 1 ]] && lfs setdirstripe -D -c "$MDTS" -i -1 "$ZDIR" 2>/dev/null || true
            lfs setstripe -c "$STRIPE" -S "$SSIZE" "$ZDIR" || true
        fi
    fi
    SA=(--zarr-path "$ZP")
fi
TH=(env PYTHONPATH="$BASE/src:${PYTHONPATH:-}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1)
COMMON=(--backend "$BE" "${SA[@]}" --n-time "$NT" --slab-t "$ST" --n-freq "$NF" --ny "$NY" --nx "$NX" --write-workers "$W_W" --read-workers "$R_W")
[[ "$SHARD" == "1" ]] && COMMON+=(--shard-slab)
[[ "$DROP" == "1" ]] && COMMON+=(--drop-cache)

if [[ "$PH" == "all" || "$PH" == "write" ]]; then
    srun -N "$NODES" -n $((NODES * W_RPN)) --ntasks-per-node="$W_RPN" -c $((CORES / W_RPN)) --cpu-bind=cores \
        "${TH[@]}" python3 "$BASE/benchmarks/bench_io_micro.py" "${COMMON[@]}" --phase write
fi
if [[ "$PH" == "all" || "$PH" == "read" ]]; then
    srun -N "$NODES" -n $((NODES * R_RPN)) --ntasks-per-node="$R_RPN" -c $((CORES / R_RPN)) --cpu-bind=cores \
        "${TH[@]}" python3 "$BASE/benchmarks/bench_io_micro.py" "${COMMON[@]}" --phase read
fi
