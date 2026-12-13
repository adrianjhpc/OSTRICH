"""Local filesystem adapter for existing .ms directories or .ms.tar archives."""
from __future__ import annotations

import re
from pathlib import Path

from .base import ArchiveAdapter, ObservationRecord


class LocalAdapter(ArchiveAdapter):
    name = "local"

    def authenticate(self, username=None, password=None, token=None) -> None:
        return None

    def extract_keys(self, obs_id: str, filename: str) -> tuple[str, str]:
        m_sb = re.search(r"SB(\d+)", filename, re.IGNORECASE)
        m_bm = re.search(r"beam(\d+)", filename, re.IGNORECASE)
        oid = obs_id or (m_sb.group(1) if m_sb else Path(filename).stem)
        sid = f"beam{int(m_bm.group(1)):02d}" if m_bm else "sub00"
        return oid, sid

    def query(self, **kwargs) -> list[ObservationRecord]:
        return []

    def stage_and_download(self, record: ObservationRecord, dest_dir: Path, verify_checksum: bool = True) -> Path:
        p = Path(record.access_url).resolve()
        if not p.exists():
            raise FileNotFoundError(f"Local MS path does not exist: {p}")
        return p
