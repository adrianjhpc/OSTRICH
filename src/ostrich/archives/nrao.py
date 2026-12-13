"""NRAO archive adapter extension point."""
from __future__ import annotations

from pathlib import Path
from .base import ArchiveAdapter, ObservationRecord


class NraoAdapter(ArchiveAdapter):
    name = "nrao"

    def authenticate(self, username=None, password=None, token=None) -> None:
        raise NotImplementedError("NRAO authentication hook not yet configured.")

    def extract_keys(self, obs_id: str, filename: str) -> tuple[str, str]:
        return obs_id, "sub00"

    def query(self, **kwargs) -> list[ObservationRecord]:
        raise NotImplementedError("NRAO TAP/API query hook not yet configured.")

    def stage_and_download(self, record: ObservationRecord, dest_dir: Path, verify_checksum: bool = True) -> Path:
        raise NotImplementedError("NRAO staging/download hook not yet configured.")
