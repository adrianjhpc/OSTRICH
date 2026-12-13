"""Direct pydaos chunked 4D CubeStore adapter (delegates to stage1/stage2 DAOSRawCube)."""
from __future__ import annotations

from typing import Literal
import numpy as np
from .base import CubeSpec, CubeStore


class RawDaosStore(CubeStore):
    backend_name = "raw-daos"

    def __init__(self, pool: str, cont: str, prefix: str = "ostrich_4d", spec: CubeSpec | None = None) -> None:
        super().__init__(spec=spec)
        self.pool = pool
        self.cont = cont
        self.prefix = prefix
        self._cube = None

    def _load_impl(self):
        from ostrich.storage.daos_raw_backend import DAOSRawCube
        return DAOSRawCube

    def create(self, spec: CubeSpec) -> None:
        self._spec = spec
        cls = self._load_impl()
        self._cube = cls(
            pool=self.pool,
            cont=self.cont,
            prefix=self.prefix,
            shape=spec.shape,
            chunks=spec.chunk_shape,
            create=True,
        )

    def open(self, mode: Literal["r", "w", "a"] = "r") -> None:
        cls = self._load_impl()
        self._cube = cls(pool=self.pool, cont=self.cont, prefix=self.prefix, create=(mode == "w"))

    def close(self) -> None:
        if self._cube is not None and hasattr(self._cube, "close"):
            self._cube.close()
        self._cube = None

    def destroy(self) -> None:
        self.close()

    def write_slab_band(self, t_slice: slice, freq_idx: int, data: np.ndarray) -> None:
        if self._cube is None:
            self.open(mode="a")
        self._cube.write_slab_band(t_slice.start, t_slice.stop, freq_idx, data)
        self._stats.bytes_written += int(data.nbytes)

    def read_spatial_tile(self, freq_idx: int, y_slice: slice, x_slice: slice, t_slice: slice | None = None) -> np.ndarray:
        if self._cube is None:
            self.open(mode="r")
        out = self._cube.read_tile(freq_idx, y_slice.start, y_slice.stop, x_slice.start, x_slice.stop)
        self._stats.bytes_read += int(out.nbytes)
        return out

    def read_cutout_4d(self, y_slice: slice, x_slice: slice, t_slice: slice | None = None, freq_slice: slice | None = None) -> np.ndarray:
        if self._cube is None:
            self.open(mode="r")
        out = self._cube.read_cutout(y_slice.start, y_slice.stop, x_slice.start, x_slice.stop)
        self._stats.bytes_read += int(out.nbytes)
        return out
