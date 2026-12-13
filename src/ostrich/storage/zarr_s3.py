"""S3 / Ceph RGW / MinIO / SRCNet Zarr 4D CubeStore."""
from __future__ import annotations

from typing import Literal
import numpy as np
from .base import CubeSpec, CubeStore


class ZarrS3Store(CubeStore):
    backend_name = "zarr-s3"

    def __init__(self, s3_uri: str, client_kwargs: dict | None = None, spec: CubeSpec | None = None) -> None:
        super().__init__(spec=spec)
        self.s3_uri = s3_uri
        self.client_kwargs = client_kwargs or {}
        self._arr = None

    def _mapper(self):
        try:
            import s3fs
        except ImportError as exc:
            raise ImportError("Install 'ostrich[s3]' (s3fs + zarr) to use zarr-s3.") from exc
        fs = s3fs.S3FileSystem(client_kwargs=self.client_kwargs)
        return s3fs.S3Map(root=self.s3_uri, s3=fs, check=False)

    def create(self, spec: CubeSpec) -> None:
        import zarr
        self._spec = spec
        self._arr = zarr.open_array(
            store=self._mapper(),
            mode="w",
            shape=spec.shape,
            chunks=spec.chunk_shape,
            dtype=spec.dtype,
            compressor=None,
        )

    def open(self, mode: Literal["r", "w", "a"] = "r") -> None:
        import zarr
        self._arr = zarr.open_array(store=self._mapper(), mode=mode)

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
