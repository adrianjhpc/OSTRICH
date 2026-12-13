"""Stage 0: MS inspection, optional observatory pre-hooks, and WSClean continuum modeling."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
import numpy as np


def inspect_ms_timesteps(ms_path: Path, preferred_slab_t: int = 40) -> tuple[int, int, int]:
    from casacore.tables import table

    with table(str(ms_path), readonly=True, ack=False) as tb:
        if "MODEL_DATA" not in tb.colnames():
            raise RuntimeError(f"MODEL_DATA column missing in {ms_path}")
        times = np.unique(tb.getcol("TIME"))

    n_uniq = int(len(times))
    if n_uniq >= preferred_slab_t:
        slab_t = preferred_slab_t
        n_time = (n_uniq // slab_t) * slab_t
    elif n_uniq >= 8:
        slab_t = max(4, n_uniq // 4)
        n_time = (n_uniq // slab_t) * slab_t
    else:
        raise RuntimeError(f"Too few unique timesteps ({n_uniq}) in {ms_path}")
    return n_uniq, slab_t, n_time


def run_wsclean(
    ms_path: Path,
    model_prefix: Path,
    container: Path | None = None,
    threads: int = 48,
    size: tuple[int, int] = (3584, 3584),
    scale: str = "2asec",
    weight: str = "briggs 0.0",
    channels_out: int = 4,
    fit_spectral_pol: int = 2,
    niter: int = 10000,
    auto_threshold: float = 3.0,
    auto_mask: float = 5.0,
    mgain: float = 0.8,
) -> Path:
    wsclean_cmd = [
        "wsclean",
        "-name", str(model_prefix),
        "-size", str(size[0]), str(size[1]),
        "-scale", scale,
        "-weight", *weight.split(),
        "-channels-out", str(channels_out),
        "-join-channels",
        "-fit-spectral-pol", str(fit_spectral_pol),
        "-niter", str(niter),
        "-auto-threshold", str(auto_threshold),
        "-auto-mask", str(auto_mask),
        "-mgain", str(mgain),
        "-update-model-required",
        "-j", str(threads),
        str(ms_path),
    ]
    if container and container.exists():
        binds = []
        for mount in ("/lustre", "/newlust"):
            if Path(mount).exists():
                binds.extend(["-B", f"{mount}:{mount}"])
        runtime = shutil.which("apptainer") or shutil.which("singularity") or "apptainer"
        cmd = [runtime, "exec", *binds, str(container), *wsclean_cmd]
    else:
        cmd = wsclean_cmd

    subprocess.run(cmd, check=True)
    cont_fits = Path(f"{model_prefix}-MFS-image.fits")
    if not cont_fits.exists():
        raise RuntimeError(f"Expected continuum image not created: {cont_fits}")
    return cont_fits
