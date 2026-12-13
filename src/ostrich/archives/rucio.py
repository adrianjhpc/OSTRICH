"""RUCIO archive adapter extension point."""
from __future__ import annotations

from pathlib import Path
from .base import ArchiveAdapter, ObservationRecord


class RucioAdapter(ArchiveAdapter):
    name = "rucio"

    def authenticate(self, username=None, password=None, token=None) -> None:
        raise NotImplementedError("RUCIO authentication hook not yet configured.")

    def extract_keys(self, obs_id: str, filename: str) -> tuple[str, str]:
        return obs_id, "sub00"

    def query(self, **kwargs) -> list[ObservationRecord]:
        raise NotImplementedError("RUCIO TAP/API query hook not yet configured.")

    def stage_and_download(self, record: ObservationRecord, dest_dir: Path, verify_checksum: bool = True) -> Path:
        raise NotImplementedError("RUCIO staging/download hook not yet configured.")
