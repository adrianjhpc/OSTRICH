#!/bin/bash
#SBATCH --ntasks-per-node=48
#SBATCH --exclusive
#SBATCH --nvram-options=1LM:1000
#SBATCH --time=00:45:00

set -euo pipefail



BASE="${OSTRICH_HOME:-/lustre/home/nx01/nx01/adrianj/ostrich}"
export PYTHONPATH="$BASE/src:${PYTHONPATH:-}"
SCANNER_CMD=(python3 -m ostrich.cli)
PROFILE="${OSTRICH_PROFILE:-askap}"
eval "$("${SCANNER_CMD[@]}" profile env "$PROFILE")"

POOL="${DAOS_POOL:-tutorial}"
PREFIX="${DAOS_PREFIX:-vaster_4d}"
BACKEND="${OSTRICH_BACKEND:-$PROF_STORAGE_BACKEND}"
NODES="${SLURM_NNODES:-8}"
CORES_PER_NODE="${OSTRICH_CORES_PER_NODE:-48}"

S1_RPN="$PROF_HPC_S1_RPN"
S2_RPN="$PROF_HPC_S2_RPN"
S1_RANKS=$((NODES * S1_RPN))
S2_RANKS=$((NODES * S2_RPN))
S1_CPUS=$((CORES_PER_NODE / S1_RPN))
S2_CPUS=$((CORES_PER_NODE / S2_RPN))

CONT="ostrich_scan_${SBID}_${BEAM}_${SLURM_JOB_ID:-0}"
ZARR_PATH="${OSTRICH_ZARR_PATH:-$WORK_DIR/cube_${SBID}_${BEAM}.zarr}"
PLOTDIR="$RESULTS_DIR"

source "$WORK_DIR/scan_meta.env"

cleanup_all() {
    local rc=$?
    if [[ "$BACKEND" == *daos* && "${CLEANUP_DAOS:-1}" == "1" ]]; then
        echo "[CLEAN ] Destroying temporary DAOS container $CONT"
        daos cont destroy "$POOL" "$CONT" --force || true
    fi
    if [[ $rc -ne 0 ]]; then
        "${SCANNER_CMD[@]}" --db "$SCAN_DB" update-state \
            --scan-key "$SCAN_KEY" --status FAILED --error "Stage 1+2 failed (rc=$rc, job=${SLURM_JOB_ID:-local})" || true
    elif [[ "${CLEANUP_SCRATCH:-1}" == "1" ]]; then
        if [[ "$MS_PATH" == "$WORK_DIR"* ]]; then
            echo "[CLEAN ] Purging scratch directory $WORK_DIR"
            rm -rf "$WORK_DIR" || true
        else
            echo "[CLEAN ] Removing temporary deep_model scratch in $WORK_DIR (preserving external MS)"
            rm -f "$WORK_DIR"/deep_model*.fits "$WORK_DIR"/scan_meta.env || true
            rm -rf "$ZARR_PATH" || true
        fi
    fi
}
trap cleanup_all EXIT

"${SCANNER_CMD[@]}" --db "$SCAN_DB" update-state --scan-key "$SCAN_KEY" --status STAGE12_RUNNING
mkdir -p "$PLOTDIR"
cp -f "$WORK_DIR/scan_meta.env" "$PLOTDIR/scan_meta.env"

echo "[SCAN  ] profile=$PROF_TELESCOPE key=$SCAN_KEY backend=$BACKEND nodes=$NODES n_time=$N_TIME slab_t=$SLAB_T shape=($N_TIME,$PROF_S1_N_FREQ,$PROF_S1_NY,$PROF_S1_NX)"
STORE_ARGS=()
if [[ "$BACKEND" == *daos* ]]; then
    daos cont create "$POOL" "$CONT" --type=POSIX
    STORE_ARGS=(--pool "$POOL" --cont "$CONT" --prefix "$PREFIX")
else
    STORE_ARGS=(--zarr-path "$ZARR_PATH")
fi

S1_ARGS=(
    --ms "$MS_PATH"
    --backend "$BACKEND"
    "${STORE_ARGS[@]}"
    --wcs-fits "$CONT_FITS"
    --n-time "$N_TIME" --slab-t "$SLAB_T"
    --n-freq "$PROF_S1_N_FREQ" --ny "$PROF_S1_NY" --nx "$PROF_S1_NX"
    --cell-arcsec "$PROF_S1_CELL_ARCSEC"
    --band-workers "$PROF_HPC_S1_BW" --frame-workers "$PROF_HPC_S1_FW" --grid-threads "$PROF_HPC_S1_GT"
)
S1_ARGS+=(--data-col "$PROF_S1_DATA_COL")
S1_ARGS+=(--briggs "$PROF_S1_BRIGGS")
if [[ "$PROF_STORAGE_COMPRESS" == "0" ]]; then S1_ARGS+=(--no-compress); fi

S2_ARGS=(
    --backend "$BACKEND"
    "${STORE_ARGS[@]}"
    --n-time "$N_TIME" --n-freq "$PROF_S1_N_FREQ" --ny "$PROF_S1_NY" --nx "$PROF_S1_NX"
    --continuum-fits "$CONT_FITS"
    --wcs-fits "$CONT_FITS"
    --plot-dir "$PLOTDIR"
)
S2_ARGS+=(--tile-size "$PROF_S2_TILE_SIZE")
S2_ARGS+=(--rfi-sigma "$PROF_S2_RFI_SIGMA")
S2_ARGS+=(--mask-thresh-mjy "$PROF_S2_CONT_MASK_MJY")
S2_ARGS+=(--mask-radius "$PROF_S2_CONT_MASK_RADIUS_PX")
S2_ARGS+=(--edge-pad "$PROF_S2_EDGE_PAD_PX")
S2_ARGS+=(--max-radius-px "$PROF_S2_MAX_RADIUS_PX")
S2_ARGS+=(--workers "$PROF_HPC_S2_WPR")
S2_ARGS+=(--candidates "$PROF_S2_MAX_CANDIDATES")
BURST_WIDTHS="${OSTRICH_BURST_WIDTHS-1,3,6,18,36}"
if [[ -n "$BURST_WIDTHS" ]]; then S2_ARGS+=(--burst-widths "$BURST_WIDTHS"); fi

t_all0=$(date +%s)

echo "=== STAGE 1: ducc0.wgridder -> $BACKEND ($NODES nodes, $S1_RANKS ranks x ${PROF_HPC_S1_FW}fw x ${PROF_HPC_S1_GT}gt) ==="
t_s1_0=$(date +%s)
srun --nodes="$NODES" --ntasks="$S1_RANKS" --ntasks-per-node="$S1_RPN" --cpus-per-task="$S1_CPUS" --cpu-bind=cores \
    env PYTHONPATH="$BASE/src:${PYTHONPATH:-}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
    python3 "$BASE/src/ostrich/stages/stage1_image.py" "${S1_ARGS[@]}"
t_s1=$(( $(date +%s) - t_s1_0 ))
echo "[E2E   ] Stage 1 wall: ${t_s1}s"

echo "=== STAGE 2: 4D Transient Search on $BACKEND ($NODES nodes, $S2_RANKS ranks x ${PROF_HPC_S2_WPR}w) ==="
t_s2_0=$(date +%s)
srun --nodes="$NODES" --ntasks="$S2_RANKS" --ntasks-per-node="$S2_RPN" --cpus-per-task="$S2_CPUS" --cpu-bind=cores \
    env PYTHONPATH="$BASE/src:${PYTHONPATH:-}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
    python3 "$BASE/src/ostrich/stages/stage2_search.py" "${S2_ARGS[@]}"
t_s2=$(( $(date +%s) - t_s2_0 ))
t_e2e=$(( $(date +%s) - t_all0 ))
echo "[E2E   ] Stage 2 wall: ${t_s2}s | Total Stage 1+2 E2E: ${t_e2e}s"

"${SCANNER_CMD[@]}" --db "$SCAN_DB" update-state \
    --scan-key "$SCAN_KEY" --status DONE \
    --s1-wall "$t_s1" --s2-wall "$t_s2" --e2e-wall "$t_e2e" \
    --candidates-csv "$PLOTDIR/candidates.csv"

"${SCANNER_CMD[@]}" --db "$SCAN_DB" vet --results "$PLOTDIR" --telescope "$PROF_TELESCOPE" --offline || true
