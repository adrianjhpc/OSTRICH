#!/bin/bash
#SBATCH --ntasks-per-node=48
#SBATCH --exclusive
#SBATCH --nvram-options=1LM:1000
#SBATCH --time=00:45:00

set -euo pipefail



BASE="${OSTRICH_HOME:-/lustre/home/nx01/nx01/adrianj/ostrich}"
export PYTHONPATH="$BASE/src:${PYTHONPATH:-}"
SCANNER_CMD=(python3 -m ostrich.cli)
POOL="${DAOS_POOL:-tutorial}"
PREFIX="${DAOS_PREFIX:-vaster_4d}"
BACKEND="${OSTRICH_BACKEND:-raw-daos}"
NODES="${SLURM_NNODES:-8}"
S1_RANKS=$((NODES * 2))
S2_RANKS=$((NODES * 4))
CONT="ostrich_scan_${SBID}_${BEAM}_${SLURM_JOB_ID:-0}"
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
        fi
    fi
}
trap cleanup_all EXIT

"${SCANNER_CMD[@]}" --db "$SCAN_DB" update-state --scan-key "$SCAN_KEY" --status STAGE12_RUNNING
mkdir -p "$PLOTDIR"
cp -f "$WORK_DIR/scan_meta.env" "$PLOTDIR/scan_meta.env"

echo "[SCAN  ] key=$SCAN_KEY backend=$BACKEND nodes=$NODES n_time=$N_TIME slab_t=$SLAB_T cont=$CONT"
if [[ "$BACKEND" == *daos* ]]; then
    daos cont create "$POOL" "$CONT" --type=POSIX
fi

t_all0=$(date +%s)

echo "=== STAGE 1: ducc0.wgridder -> $BACKEND ($NODES nodes, $S1_RANKS ranks x 24fw x 1gt) ==="
t_s1_0=$(date +%s)
srun --nodes="$NODES" --ntasks="$S1_RANKS" --ntasks-per-node=2 --cpus-per-task=24 --cpu-bind=cores \
    env PYTHONPATH="$BASE/src:${PYTHONPATH:-}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
    python3 "$BASE/src/ostrich/stages/stage1_image.py" \
    --ms "$MS_PATH" \
    --backend "$BACKEND" \
    --pool "$POOL" --cont "$CONT" --prefix "$PREFIX" \
    --wcs-fits "$CONT_FITS" \
    --n-time "$N_TIME" --slab-t "$SLAB_T" --n-freq 8 --ny 3584 --nx 3584 \
    --cell-arcsec 2.0 --briggs 0.0 \
    --band-workers 1 --frame-workers 24 --grid-threads 1 --no-compress
t_s1=$(( $(date +%s) - t_s1_0 ))
echo "[E2E   ] Stage 1 wall: ${t_s1}s"

echo "=== STAGE 2: 4D Transient Search on $BACKEND ($NODES nodes, $S2_RANKS ranks x 7w) ==="
t_s2_0=$(date +%s)
srun --nodes="$NODES" --ntasks="$S2_RANKS" --ntasks-per-node=4 --cpus-per-task=12 --cpu-bind=cores \
    env PYTHONPATH="$BASE/src:${PYTHONPATH:-}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
    python3 "$BASE/src/ostrich/stages/stage2_search.py" \
    --backend "$BACKEND" \
    --pool "$POOL" --cont "$CONT" --prefix "$PREFIX" \
    --continuum-fits "$CONT_FITS" \
    --wcs-fits "$CONT_FITS" \
    --workers 7 --candidates 15 \
    --plot-dir "$PLOTDIR"
t_s2=$(( $(date +%s) - t_s2_0 ))
t_e2e=$(( $(date +%s) - t_all0 ))
echo "[E2E   ] Stage 2 wall: ${t_s2}s | Total Stage 1+2 E2E: ${t_e2e}s"

"${SCANNER_CMD[@]}" --db "$SCAN_DB" update-state \
    --scan-key "$SCAN_KEY" --status DONE \
    --s1-wall "$t_s1" --s2-wall "$t_s2" --e2e-wall "$t_e2e" \
    --candidates-csv "$PLOTDIR/candidates.csv"

"${SCANNER_CMD[@]}" --db "$SCAN_DB" vet --results "$PLOTDIR" --telescope "${OSTRICH_PROFILE:-askap}" --offline || true
