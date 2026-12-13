"""POSIX filesystem 4D CubeStore (Lustre / GPFS / local NVMe) with optional Zarr."""
from __future__ import annotations

import json
import shutil
import time
from dataclasses import asdict
from pathlib import Path
from typing import Literal

import numpy as np

from .base import CubeSpec, CubeStore


class ZarrPosixStore(CubeStore):
    backend_name = "zarr-posix"

    def __init__(self, root_path: str | Path, spec: CubeSpec | None = None) -> None:
        super().__init__(spec=spec)
        self.root = Path(root_path)
        self._arr = None

    @property
    def _meta_file(self) -> Path:
        return self.root / "ostrich_spec.json"

    def create(self, spec: CubeSpec) -> None:
        self._spec = spec
        self.root.mkdir(parents=True, exist_ok=True)
        self._meta_file.write_text(json.dumps(asdict(spec), indent=2))
        try:
            import zarr

            store = zarr.DirectoryStore(str(self.root / "cube.zarr"))
            self._arr = zarr.open_array(
                store=store,
                mode="w",
                shape=spec.shape,
                chunks=spec.chunk_shape,
                dtype=spec.dtype,
                compressor=None,
            )
        except ImportError:
            mm_path = self.root / "cube.npy"
            mm = np.lib.format.open_memmap(mm_path, mode="w+", dtype=spec.dtype, shape=spec.shape)
            mm.flush()
            self._arr = mm

    def open(self, mode: Literal["r", "w", "a"] = "r") -> None:
        if self._spec is None and self._meta_file.exists():
            raw = json.loads(self._meta_file.read_text())
            raw["shape"] = tuple(raw["shape"])
            raw["chunk_shape"] = tuple(raw["chunk_shape"])
            self._spec = CubeSpec(**raw)
        zpath = self.root / "cube.zarr"
        if zpath.exists():
            import zarr

            self._arr = zarr.open_array(zarr.DirectoryStore(str(zpath)), mode=mode)
        else:
            mm_mode = "r" if mode == "r" else "r+"
            self._arr = np.load(self.root / "cube.npy", mmap_mode=mm_mode)

    def close(self) -> None:
        if hasattr(self._arr, "flush"):
            self._arr.flush()
        self._arr = None

    def destroy(self) -> None:
        self.close()
        if self.root.exists():
            shutil.rmtree(self.root, ignore_errors=True)

    def write_slab_band(self, t_slice: slice, freq_idx: int, data: np.ndarray) -> None:
        if self._arr is None:
            self.open(mode="a")
        t0 = time.perf_counter()
        self._arr[t_slice, freq_idx, :, :] = data
        self._stats.write_time_s += time.perf_counter() - t0
        self._stats.bytes_written += int(data.nbytes)

    def read_spatial_tile(
        self,
        freq_idx: int,
        y_slice: slice,
        x_slice: slice,
        t_slice: slice | None = None,
    ) -> np.ndarray:
        if self._arr is None:
            self.open(mode="r")
        ts = t_slice if t_slice is not None else slice(None)
        t0 = time.perf_counter()
        out = np.asarray(self._arr[ts, freq_idx, y_slice, x_slice])
        self._stats.read_time_s += time.perf_counter() - t0
        self._stats.bytes_read += int(out.nbytes)
        return out

    def read_cutout_4d(
        self,
        y_slice: slice,
        x_slice: slice,
        t_slice: slice | None = None,
        freq_slice: slice | None = None,
    ) -> np.ndarray:
        if self._arr is None:
            self.open(mode="r")
        ts = t_slice if t_slice is not None else slice(None)
        fs = freq_slice if freq_slice is not None else slice(None)
        t0 = time.perf_counter()
        out = np.asarray(self._arr[ts, fs, y_slice, x_slice])
        self._stats.read_time_s += time.perf_counter() - t0
        self._stats.bytes_read += int(out.nbytes)
        return out
