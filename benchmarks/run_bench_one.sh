#!/bin/bash
#SBATCH --ntasks-per-node=48
#SBATCH --exclusive
#SBATCH --nvram-options=1LM:1000
#SBATCH --time=00:45:00

set -euo pipefail




DEFAULT_POOL="tutorial"
BASE="${OSTRICH_HOME:-$PWD}"
export PYTHONPATH="$BASE/src:${PYTHONPATH:-}"
eval "$(python3 -m ostrich.cli profile env "${OSTRICH_PROFILE:-askap}")"

BE="${BENCH_BACKEND:?}"; S1_BE="${BENCH_S1_BACKEND:-$BE}"; S2_BE="${BENCH_S2_BACKEND:-$BE}"
NODES="${SLURM_NNODES:-8}"; CORES="${OSTRICH_CORES_PER_NODE:-48}"
NT="${BENCH_N_TIME:-1800}"; ST="${BENCH_SLAB_T:-$PROF_S1_SLAB_T}"; PH="${BENCH_PHASE:-all}"
POOL="${DAOS_POOL:-$DEFAULT_POOL}"; CONT="${BENCH_CONT:-ostrich_b_${BE//-/_}_${SLURM_JOB_ID:-0}}"
ZDIR="${BENCH_ZARR_DIR:-/newlust/$USER/ostrich_bench/$CONT}"; ZP="$ZDIR/cube.zarr"
S1_RPN="${BENCH_S1_RPN:-$PROF_HPC_S1_RPN}"; S2_RPN="${BENCH_S2_RPN:-$PROF_HPC_S2_RPN}"
S1_N=$((NODES * S1_RPN)); S2_N=$((NODES * S2_RPN))
S1_C=$((CORES / S1_RPN)); S2_C=$((CORES / S2_RPN))
mkdir -p "$BENCH_RUN_DIR"

cleanup() {
    [[ "${BENCH_KEEP_CUBE:-0}" == "1" ]] && return
    if [[ "$BE" == *daos* ]]; then daos cont destroy "$POOL" "$CONT" --force || true
    else rm -rf "$ZDIR" || true; fi
}
trap cleanup EXIT

echo "[BENCH ] backend=$BE s1=$S1_BE s2=$S2_BE nodes=$NODES n_time=$NT slab_t=$ST phase=$PH stripe=${BENCH_LUSTRE_STRIPE:-1} job=${SLURM_JOB_ID:-0}"
if [[ "$BE" == *daos* ]]; then
    [[ "$PH" == "all" || "$PH" == "write" ]] && daos cont create "$POOL" "$CONT" --type=POSIX
    SA=(--pool "$POOL" --cont "$CONT" --prefix "bench_${BE//-/_}")
else
    if [[ "$PH" == "all" || "$PH" == "write" ]]; then
        rm -rf "$ZDIR" && mkdir -p "$ZDIR"
        command -v lfs >/dev/null 2>&1 && lfs setstripe -c "${BENCH_LUSTRE_STRIPE:-1}" "$ZDIR" || true
    fi
    SA=(--zarr-path "$ZP")
fi
TH=(env PYTHONPATH="$BASE/src:${PYTHONPATH:-}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1)
if [[ "$PH" == "all" || "$PH" == "write" ]]; then
    echo "=== BENCH B1: Stage 1 Write ($BE, ${NODES}N) ==="
    t0=$(date +%s)
    srun -N "$NODES" -n "$S1_N" --ntasks-per-node="$S1_RPN" -c "$S1_C" --cpu-bind=cores \
        "${TH[@]}" python3 "$BASE/src/ostrich/stages/stage1_image.py" \
        --ms "$BENCH_MS" --backend "$S1_BE" "${SA[@]}" --wcs-fits "$BENCH_CONT_FITS" \
        --data-col "$PROF_S1_DATA_COL" --briggs "$PROF_S1_BRIGGS" --no-compress \
        --n-time "$NT" --slab-t "$ST" --n-freq "$PROF_S1_N_FREQ" --ny "$PROF_S1_NY" --nx "$PROF_S1_NX" \
        --cell-arcsec "$PROF_S1_CELL_ARCSEC" --band-workers "$PROF_HPC_S1_BW" \
        --frame-workers "$PROF_HPC_S1_FW" --grid-threads "$PROF_HPC_S1_GT"
    echo "[BENCH_TIME] b1_wall_s=$(( $(date +%s) - t0 ))"
fi
if [[ "$PH" == "all" || "$PH" == "read" ]]; then
    echo "=== BENCH B2: Stage 2 Pure Read --io-only ($BE, ${NODES}N) ==="
    t0=$(date +%s)
    srun -N "$NODES" -n "$S2_N" --ntasks-per-node="$S2_RPN" -c "$S2_C" --cpu-bind=cores \
        "${TH[@]}" python3 "$BASE/src/ostrich/stages/stage2_search.py" \
        --backend "$S2_BE" "${SA[@]}" --n-time "$NT" --n-freq "$PROF_S1_N_FREQ" --ny "$PROF_S1_NY" --nx "$PROF_S1_NX" --io-only --no-plots --tile-size "$PROF_S2_TILE_SIZE" --workers "$PROF_HPC_S2_WPR"
    echo "[BENCH_TIME] b2_io_wall_s=$(( $(date +%s) - t0 ))"

    echo "=== BENCH B3: Stage 2 Full Search + Cutouts ($BE, ${NODES}N) ==="
    t0=$(date +%s)
    srun -N "$NODES" -n "$S2_N" --ntasks-per-node="$S2_RPN" -c "$S2_C" --cpu-bind=cores \
        "${TH[@]}" python3 "$BASE/src/ostrich/stages/stage2_search.py" \
        --backend "$S2_BE" "${SA[@]}" --n-time "$NT" --n-freq "$PROF_S1_N_FREQ" --ny "$PROF_S1_NY" --nx "$PROF_S1_NX" --continuum-fits "$BENCH_CONT_FITS" --wcs-fits "$BENCH_CONT_FITS" \
        --plot-dir "$BENCH_RUN_DIR/plots" --no-plots --tile-size "$PROF_S2_TILE_SIZE" \
        --rfi-sigma "$PROF_S2_RFI_SIGMA" --mask-thresh-mjy "$PROF_S2_CONT_MASK_MJY" \
        --mask-radius "$PROF_S2_CONT_MASK_RADIUS_PX" --edge-pad "$PROF_S2_EDGE_PAD_PX" \
        --max-radius-px "$PROF_S2_MAX_RADIUS_PX" --candidates "$PROF_S2_MAX_CANDIDATES" --workers "$PROF_HPC_S2_WPR"
    echo "[BENCH_TIME] b3_search_wall_s=$(( $(date +%s) - t0 ))"
fi
