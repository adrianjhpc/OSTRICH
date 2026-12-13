"""Backend-agnostic 4D CubeStore interface."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np


@dataclass(frozen=True)
class CubeSpec:
    shape: tuple[int, int, int, int]
    chunk_shape: tuple[int, int, int, int]
    dtype: str = "float32"
    compression: str | None = None
    wcs_header: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def nbytes(self) -> int:
        return int(np.prod(self.shape)) * np.dtype(self.dtype).itemsize

    @property
    def gib(self) -> float:
        return self.nbytes / (1024**3)


@dataclass
class StoreStats:
    backend: str
    bytes_written: int = 0
    bytes_read: int = 0
    write_time_s: float = 0.0
    read_time_s: float = 0.0
    retries: int = 0


class CubeStore(ABC):
    backend_name: str = "base"

    def __init__(self, spec: CubeSpec | None = None) -> None:
        self._spec = spec
        self._stats = StoreStats(backend=self.backend_name)

    @property
    def spec(self) -> CubeSpec:
        if self._spec is None:
            raise RuntimeError("CubeStore has not been created or opened yet.")
        return self._spec

    @property
    def stats(self) -> StoreStats:
        return self._stats

    @abstractmethod
    def create(self, spec: CubeSpec) -> None:
        ...

    @abstractmethod
    def open(self, mode: Literal["r", "w", "a"] = "r") -> None:
        ...

    @abstractmethod
    def close(self) -> None:
        ...

    @abstractmethod
    def destroy(self) -> None:
        ...

    @abstractmethod
    def write_slab_band(self, t_slice: slice, freq_idx: int, data: np.ndarray) -> None:
        ...

    @abstractmethod
    def read_spatial_tile(
        self,
        freq_idx: int,
        y_slice: slice,
        x_slice: slice,
        t_slice: slice | None = None,
    ) -> np.ndarray:
        ...

    @abstractmethod
    def read_cutout_4d(
        self,
        y_slice: slice,
        x_slice: slice,
        t_slice: slice | None = None,
        freq_slice: slice | None = None,
    ) -> np.ndarray:
        ...

    def __enter__(self) -> CubeStore:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
