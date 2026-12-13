#!/bin/bash
#SBATCH --ntasks-per-node=48
#SBATCH --exclusive
#SBATCH --nvram-options=1LM:1000
#SBATCH --nodes=1
#SBATCH --time=02:00:00

set -euo pipefail

module load apptainer/1.0.2

BASE="${OSTRICH_HOME:-/lustre/home/nx01/nx01/adrianj/ostrich}"
export PYTHONPATH="$BASE/src:${PYTHONPATH:-}"
SCANNER_CMD=(python3 -m ostrich.cli)
PROFILE="${OSTRICH_PROFILE:-askap}"
eval "$("${SCANNER_CMD[@]}" profile env "$PROFILE")"

WSCLEAN_SIF="${WSCLEAN_SIF:-$BASE/containers/wsclean.sif}"
VASTER_SRC="/lustre/home/nx01/nx01/adrianj/vast-fastdetection/src"

on_err() {
    local rc=$?
    "${SCANNER_CMD[@]}" --db "$SCAN_DB" update-state \
        --scan-key "$SCAN_KEY" --status FAILED --error "Stage 0 failed (rc=$rc, job=${SLURM_JOB_ID:-local})" || true
    exit $rc
}
trap on_err ERR

"${SCANNER_CMD[@]}" --db "$SCAN_DB" update-state --scan-key "$SCAN_KEY" --status STAGE0_RUNNING
mkdir -p "$WORK_DIR" "$RESULTS_DIR"

# 1. Resolve or unpack MS
MS_PATH=""
if [[ -d "$INPUT_PATH" ]]; then
    MS_PATH="$INPUT_PATH"
elif [[ -f "$INPUT_PATH" ]]; then
    echo "[STAGE0] Unpacking $INPUT_PATH -> $WORK_DIR"
    tar -xf "$INPUT_PATH" -C "$WORK_DIR"
    MS_PATH=$(find "$WORK_DIR" -maxdepth 3 -type d \( -name "*.ms" -o -name "*.MS" \) | head -n 1)
else
    echo "[STAGE0] ERROR: INPUT_PATH not found: $INPUT_PATH" >&2
    exit 1
fi
[[ -n "$MS_PATH" && -d "$MS_PATH" ]] || { echo "[STAGE0] ERROR: No .ms directory found after unpack" >&2; exit 1; }
echo "[STAGE0] Profile=$PROF_TELESCOPE | Using MS: $MS_PATH"

# 2. Optional ASKAP flux rescale & direction fix
if [[ "${RUN_ASKAP_FIX:-0}" == "1" ]]; then
    echo "[STAGE0] Running askapsoft_rescale + fix_dir..."
    PYTHONPATH="$VASTER_SRC:${PYTHONPATH:-}" python3 "$VASTER_SRC/vaster/askapsoft_rescale.py" "$MS_PATH" "${MS_PATH}.corrected"
    PYTHONPATH="$VASTER_SRC:${PYTHONPATH:-}" python3 "$VASTER_SRC/vaster/fix_dir.py" "${MS_PATH}.corrected"
    MS_PATH="${MS_PATH}.corrected"
fi

# 3. Deep continuum model via Apptainer WSClean using profile wsclean_args
[[ -f "$WSCLEAN_SIF" ]] || { echo "[STAGE0] ERROR: WSCLEAN_SIF not found: $WSCLEAN_SIF" >&2; exit 1; }
MODEL_PREFIX="$WORK_DIR/deep_model"
CONT_FITS="${MODEL_PREFIX}-MFS-image.fits"
echo "[STAGE0] Running Apptainer WSClean (profile=$PROF_TELESCOPE): ${PROF_WSCLEAN_ARGS[*]}"
t0=$(date +%s)
apptainer exec -B /lustre:/lustre -B /newlust:/newlust "$WSCLEAN_SIF" \
    wsclean -name "$MODEL_PREFIX" \
    "${PROF_WSCLEAN_ARGS[@]}" \
    -update-model-required -j 48 "$MS_PATH"
t1=$(date +%s)
echo "[STAGE0] WSClean finished in $((t1 - t0))s"

# 4. Inspect MS timesteps & verify MODEL_DATA using profile slab_t / n_time defaults
python3 - "$MS_PATH" "$CONT_FITS" "$WORK_DIR/scan_meta.env" "$PROF_S1_SLAB_T" "$PROF_S1_N_TIME" <<'PYEOF'
import sys
from pathlib import Path
import numpy as np
from casacore.tables import table

ms_path, cont_fits, meta_out, pref_slab_s, req_ntime_s = sys.argv[1:6]
pref_slab_t = int(pref_slab_s)
if not Path(cont_fits).exists():
    raise RuntimeError(f"Expected continuum FITS not found: {cont_fits}")

with table(ms_path, readonly=True, ack=False) as tb:
    if "MODEL_DATA" not in tb.colnames():
        raise RuntimeError(f"MODEL_DATA column missing after WSClean in {ms_path}")
    times = np.unique(tb.getcol("TIME"))

n_uniq = int(len(times))
if n_uniq >= pref_slab_t:
    slab_t = pref_slab_t
    n_time = (n_uniq // slab_t) * slab_t
elif n_uniq >= 8:
    slab_t = max(4, n_uniq // 4)
    n_time = (n_uniq // slab_t) * slab_t
else:
    raise RuntimeError(f"Too few unique timesteps ({n_uniq}) for transient search in {ms_path}")

if req_ntime_s != "auto" and req_ntime_s.isdigit():
    n_time = min(n_time, (int(req_ntime_s) // slab_t) * slab_t)

Path(meta_out).write_text(
    f'MS_PATH="{ms_path}"\n'
    f'CONT_FITS="{cont_fits}"\n'
    f'N_UNIQUE_T={n_uniq}\n'
    f'SLAB_T={slab_t}\n'
    f'N_TIME={n_time}\n'
)
print(f"[STAGE0] Verified MODEL_DATA | unique_t={n_uniq} -> n_time={n_time} slab_t={slab_t}")
PYEOF

source "$WORK_DIR/scan_meta.env"
"${SCANNER_CMD[@]}" --db "$SCAN_DB" update-state \
    --scan-key "$SCAN_KEY" --status STAGE0_DONE --ms-path "$MS_PATH" --n-time "$N_TIME"
