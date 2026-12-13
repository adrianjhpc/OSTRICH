"""Optional external zarr-DAOS backend adapter (loaded lazily only when selected)."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Literal

import numpy as np

from .base import CubeSpec, CubeStore


def _import_zarr_daos():
    """Import external zarr-DAOS package without hardcoding repo paths."""
    ext_path = os.environ.get("OSTRICH_ZARR_DAOS_PATH")
    if ext_path and Path(ext_path).exists() and ext_path not in sys.path:
        sys.path.insert(0, ext_path)
    try:
        import zarr_daos  # type: ignore
        return zarr_daos
    except ImportError as exc:
        raise ImportError(
            "The 'zarr-daos' backend requires the external 'zarr-DAOS' package. "
            "Install it in your environment or set OSTRICH_ZARR_DAOS_PATH=/path/to/zarr-DAOS."
        ) from exc


class ZarrDaosStore(CubeStore):
    backend_name = "zarr-daos"

    def __init__(self, pool: str, cont: str, prefix: str = "ostrich_4d", spec: CubeSpec | None = None) -> None:
        super().__init__(spec=spec)
        self.pool = pool
        self.cont = cont
        self.prefix = prefix
        self._arr = None

    def create(self, spec: CubeSpec) -> None:
        zarr_daos = _import_zarr_daos()
        import zarr

        self._spec = spec
        store = zarr_daos.DAOSStore(pool=self.pool, cont=self.cont, prefix=self.prefix)
        self._arr = zarr.open_array(
            store=store,
            mode="w",
            shape=spec.shape,
            chunks=spec.chunk_shape,
            dtype=spec.dtype,
            compressor=None,
        )

    def open(self, mode: Literal["r", "w", "a"] = "r") -> None:
        zarr_daos = _import_zarr_daos()
        import zarr

        store = zarr_daos.DAOSStore(pool=self.pool, cont=self.cont, prefix=self.prefix)
        self._arr = zarr.open_array(store=store, mode=mode)

    def close(self) -> None:
        self._arr = None

    def destroy(self) -> None:
        self.close()

    def write_slab_band(self, t_slice: slice, freq_idx: int, data: np.ndarray) -> None:
        if self._arr is None:
            self.open(mode="a")
        self._arr[t_slice, freq_idx, :, :] = data
        self._stats.bytes_written += int(data.nbytes)

    def read_spatial_tile(self, freq_idx: int, y_slice: slice, x_slice: slice, t_slice: slice | None = None) -> np.ndarray:
        if self._arr is None:
            self.open(mode="r")
        ts = t_slice if t_slice is not None else slice(None)
        out = np.asarray(self._arr[ts, freq_idx, y_slice, x_slice])
        self._stats.bytes_read += int(out.nbytes)
        return out

    def read_cutout_4d(self, y_slice: slice, x_slice: slice, t_slice: slice | None = None, freq_slice: slice | None = None) -> np.ndarray:
        if self._arr is None:
            self.open(mode="r")
        ts = t_slice if t_slice is not None else slice(None)
        fs = freq_slice if freq_slice is not None else slice(None)
        out = np.asarray(self._arr[ts, fs, y_slice, x_slice])
        self._stats.bytes_read += int(out.nbytes)
        return out
