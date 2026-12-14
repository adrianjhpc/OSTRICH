"""Telescope profile loader and runtime Measurement Set geometry resolver."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROFILES_DIR = REPO_ROOT / "profiles"


@dataclass
class TelescopeProfile:
    telescope: str
    description: str
    archive: dict[str, Any] = field(default_factory=dict)
    stage0: dict[str, Any] = field(default_factory=dict)
    stage1: dict[str, Any] = field(default_factory=dict)
    storage: dict[str, Any] = field(default_factory=dict)
    stage2: dict[str, Any] = field(default_factory=dict)
    hpc: dict[str, Any] = field(default_factory=dict)


_POSIX_DEFAULT_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*):-(.*?)\}")


def _expand_env(obj: Any) -> Any:
    if isinstance(obj, str):
        obj = _POSIX_DEFAULT_RE.sub(lambda m: os.environ.get(m.group(1)) or m.group(2), obj)
        return os.path.expandvars(obj)
    if isinstance(obj, list):
        return [_expand_env(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _expand_env(v) for k, v in obj.items()}
    return obj


def load_profile(name_or_path: str | Path, profiles_dir: Path | None = None) -> TelescopeProfile:
    p = Path(name_or_path)
    if not p.exists():
        pdir = profiles_dir or DEFAULT_PROFILES_DIR
        p = pdir / f"{name_or_path}.yaml"
    if not p.exists():
        raise FileNotFoundError(f"Telescope profile not found: {name_or_path} (searched {p})")

    raw = _expand_env(yaml.safe_load(p.read_text()) or {})
    return TelescopeProfile(
        telescope=str(raw.get("telescope", p.stem)),
        description=str(raw.get("description", "")),
        archive=dict(raw.get("archive", {})),
        stage0=dict(raw.get("stage0", {})),
        stage1=dict(raw.get("stage1", {})),
        storage=dict(raw.get("storage", {})),
        stage2=dict(raw.get("stage2", {})),
        hpc=dict(raw.get("hpc", {})),
    )


def list_profiles(profiles_dir: Path | None = None) -> list[str]:
    pdir = profiles_dir or DEFAULT_PROFILES_DIR
    if not pdir.exists():
        return []
    return sorted(p.stem for p in pdir.glob("*.yaml"))

import shlex


def build_wsclean_args(prof: TelescopeProfile) -> list[str]:
    """Convert stage0.wsclean_args from a YAML profile into WSClean CLI flags."""
    w = dict(prof.stage0.get("wsclean_args", {}))
    sz = w.get("size", [3584, 3584])
    out = ["-size", str(int(sz[0])), str(int(sz[1]))]
    if "scale" in w:
        out += ["-scale", str(w["scale"])]
    if "weight" in w:
        out += ["-weight", *str(w["weight"]).split()]
    if w.get("multiscale"):
        out.append("-multiscale")
    if "channels_out" in w:
        out += ["-channels-out", str(int(w["channels_out"]))]
    if w.get("join_channels", True):
        out.append("-join-channels")
    if "fit_spectral_pol" in w:
        out += ["-fit-spectral-pol", str(int(w["fit_spectral_pol"]))]
    for key, flag in (
        ("niter", "-niter"),
        ("auto_threshold", "-auto-threshold"),
        ("auto_mask", "-auto-mask"),
        ("mgain", "-mgain"),
    ):
        if key in w:
            out += [flag, str(w[key])]
    return out


def profile_shell_exports(prof: TelescopeProfile) -> str:
    """Render shell-safe PROF_* assignments for Slurm Stage 0 / Stage 1+2."""
    s1, st, s2, hpc = prof.stage1, prof.storage, prof.stage2, prof.hpc
    scalars = {
        "PROF_TELESCOPE": prof.telescope,
        "PROF_S0_ENABLED": "1" if prof.stage0.get("enabled", True) else "0",
        "PROF_S1_DATA_COL": str(s1.get("data_col", "DATA")),
        "PROF_S1_N_TIME": str(s1.get("n_time", "auto")),
        "PROF_S1_SLAB_T": str(int(s1.get("slab_t", 40))),
        "PROF_S1_N_FREQ": str(int(s1.get("n_freq", 8))),
        "PROF_S1_NY": str(int(s1.get("ny", 3584))),
        "PROF_S1_NX": str(int(s1.get("nx", 3584))),
        "PROF_S1_CELL_ARCSEC": str(s1.get("cell_arcsec", 2.0)),
        "PROF_S1_BRIGGS": str(s1.get("briggs", 0.0)),
        "PROF_STORAGE_BACKEND": str(st.get("default_backend", "raw-daos")),
        "PROF_STORAGE_COMPRESS": "1" if st.get("compression") else "0",
        "PROF_S2_TILE_SIZE": str(int(s2.get("tile_size", 512))),
        "PROF_S2_RFI_SIGMA": str(s2.get("rfi_sigma", 5.0)),
        "PROF_S2_EDGE_PAD_PX": str(int(s2.get("edge_pad_px", 128))),
        "PROF_S2_MAX_RADIUS_PX": str(int(s2.get("max_radius_px", 0))),
        "PROF_S2_CONT_MASK_MJY": str(s2.get("cont_mask_mjy", 10.0)),
        "PROF_S2_CONT_MASK_RADIUS_PX": str(int(s2.get("cont_mask_radius_px", 24))),
        "PROF_S2_MAX_CANDIDATES": str(int(s2.get("max_candidates", 15))),
        "PROF_S2_MIN_CHI2": str(s2.get("min_chi2", 3.5)),
        "PROF_HPC_S1_RPN": str(int(hpc.get("s1_ranks_per_node", 2))),
        "PROF_HPC_S1_BW": str(int(hpc.get("s1_band_workers", 1))),
        "PROF_HPC_S1_FW": str(int(hpc.get("s1_frame_workers", 24))),
        "PROF_HPC_S1_GT": str(int(hpc.get("s1_grid_threads", 1))),
        "PROF_HPC_S2_RPN": str(int(hpc.get("s2_ranks_per_node", 4))),
        "PROF_HPC_S2_WPR": str(int(hpc.get("s2_workers_per_rank", 7))),
    }
    lines = [f"{k}={shlex.quote(v)}" for k, v in scalars.items()]
    wargs = " ".join(shlex.quote(a) for a in build_wsclean_args(prof))
    lines.append(f"PROF_WSCLEAN_ARGS=({wargs})")
    return "\n".join(lines)
