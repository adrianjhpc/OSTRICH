#!/bin/bash
#SBATCH --job-name=e2e_ducc_daos_8n
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=48
#SBATCH --exclusive
#SBATCH --time=02:00:00
#SBATCH --output=e2e_ducc_daos_8n.%j.out
#SBATCH --nvram-options=1LM:1000

set -euo pipefail

MS="/newlust/adrianj/askap_ms/scienceData.EMU_2129-04B.SB75059.EMU_2129-04B.beam20_averaged_cal.leakage.ms"
CONT_FITS="/newlust/zarr_lustre_tmp/vaster_4d_1800x8/deep_model-MFS-image.fits"
POOL="tutorial"
BACKEND="${BACKEND:-raw-daos}"
CONT="vaster_4d_1800x8_ducc_raw"
PREFIX="vaster_4d"
SCRIPT_DIR="${OSTRICH_HOME:-/lustre/home/nx01/nx01/adrianj/ostrich}"
PLOTDIR="./vaster_4d_candidates_e2e_ducc_${SLURM_JOB_ID}"

module load gnu/11.2.0
module load python3/3.12.14
module load mpi

unset FI_PROVIDER FI_PROVIDER_PATH RAW_CUTOUT_WORKERS
export I_MPI_OFI_LIBRARY_INTERNAL=0
export I_MPI_FABRICS=shm:ofi
GCC_LIBDIR="$(dirname "$(readlink -f "$(g++ -print-file-name=libstdc++.so.6)")")"
export LD_LIBRARY_PATH="${GCC_LIBDIR}:/usr/lib64:$(echo "${LD_LIBRARY_PATH:-}" | tr ':' '\n' | grep -vE '/usr/ofi|libfabric' | paste -sd ':' -)"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export ZARR_ASYNC__CONCURRENCY=4

daos cont query "$POOL" "$CONT" >/dev/null 2>&1 || daos cont create "$POOL" "$CONT"

echo "=== STAGE 1: Distributed ducc0.wgridder -> DAOS ($BACKEND, 8 nodes, 16 ranks x 1bw x 24fw x 1gt) ==="
t0=$(date +%s)
srun --nodes=8 --ntasks=16 --ntasks-per-node=2 --cpus-per-task=24 --cpu-bind=sockets \
    python3 -u "$SCRIPT_DIR/src/ostrich/stages/stage1_image.py" \
    --ms "$MS" \
    --backend "$BACKEND" --pool "$POOL" --cont "$CONT" --prefix "$PREFIX" \
    --wcs-fits "$CONT_FITS" \
    --n-time 1800 --n-freq 8 --ny 3584 --nx 3584 --cell-arcsec 2.0 \
    --briggs 0.0 --weight-padding 1.2 --epsilon 1e-4 \
    --no-flip-u --flip-v \
    --band-workers 1 --frame-workers 24 --grid-threads 1 --no-compress
t1=$(date +%s)
echo "[E2E   ] Stage 1 (ducc0 -> DAOS) wall: $((t1 - t0))s"

echo "=== STAGE 2: VASTER 4D Search on DAOS ($BACKEND, 8 nodes, 32 ranks x 7w) ==="
srun --nodes=8 --ntasks=32 --ntasks-per-node=4 --cpus-per-task=12 --cpu-bind=cores \
    python3 -u "$SCRIPT_DIR/src/ostrich/stages/stage2_search.py" \
    --backend "$BACKEND" --pool "$POOL" --cont "$CONT" --prefix "$PREFIX" \
    --continuum-fits "$CONT_FITS" \
    --mask-thresh-mjy 10.0 --mask-radius 24 --rfi-sigma 5.0 \
    --workers 7 --candidates 15 --plot-dir "$PLOTDIR"
t2=$(date +%s)
echo "[E2E   ] Stage 2 (VASTER search) wall: $((t2 - t1))s | Total E2E: $((t2 - t0))s"
