"""Abstract ArchiveAdapter interface for observatory visibility archives."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ObservationRecord:
    scan_key: str
    obs_id: str
    sub_id: str
    telescope: str
    project: str
    filename: str
    access_url: str
    release_date: str | None = None
    ra_deg: float | None = None
    dec_deg: float | None = None
    exptime_s: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class ArchiveAdapter(ABC):
    name: str = "base"

    @abstractmethod
    def authenticate(
        self,
        username: str | None = None,
        password: str | None = None,
        token: str | None = None,
    ) -> None:
        ...

    @abstractmethod
    def query(
        self,
        obs_ids: list[str] | None = None,
        project: str | None = None,
        since: str | None = None,
        coord: tuple[float, float] | None = None,
        radius_deg: float = 2.0,
        sub_ids: list[str] | None = None,
        filename_like: str | None = None,
        include_unreleased: bool = False,
        limit: int = 200,
    ) -> list[ObservationRecord]:
        ...

    @abstractmethod
    def stage_and_download(
        self,
        record: ObservationRecord,
        dest_dir: Path,
        verify_checksum: bool = True,
    ) -> Path:
        ...

    @abstractmethod
    def extract_keys(self, obs_id: str, filename: str) -> tuple[str, str]:
        ...
