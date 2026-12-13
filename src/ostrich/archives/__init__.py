"""Archive adapter registry."""
from __future__ import annotations

from .base import ArchiveAdapter, ObservationRecord
from .casda import CasdaAdapter
from .local import LocalAdapter
from .nrao import NraoAdapter
from .rucio import RucioAdapter
from .sarao import SaraoAdapter

_REGISTRY: dict[str, type[ArchiveAdapter]] = {
    "casda": CasdaAdapter,
    "local": LocalAdapter,
    "sarao": SaraoAdapter,
    "nrao": NraoAdapter,
    "rucio": RucioAdapter,
}


def get_archive_adapter(name: str) -> ArchiveAdapter:
    key = name.lower()
    if key not in _REGISTRY:
        raise ValueError(f"Unknown archive adapter '{name}'. Available: {sorted(_REGISTRY)}")
    return _REGISTRY[key]()


__all__ = ["ArchiveAdapter", "ObservationRecord", "get_archive_adapter"]
