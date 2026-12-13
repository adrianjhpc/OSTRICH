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
