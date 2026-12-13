"""Storage backend factory (zarr-DAOS remains an optional external dependency)."""
from __future__ import annotations

from .base import CubeSpec, CubeStore, StoreStats
from .raw_daos import RawDaosStore
from .zarr_daos import ZarrDaosStore
from .zarr_posix import ZarrPosixStore
from .zarr_s3 import ZarrS3Store


def open_cube_store(backend: str, **kwargs) -> CubeStore:
    bk = backend.lower()
    if bk == "raw-daos":
        return RawDaosStore(pool=kwargs["pool"], cont=kwargs["cont"], prefix=kwargs.get("prefix", "ostrich_4d"))
    if bk == "zarr-daos":
        return ZarrDaosStore(pool=kwargs["pool"], cont=kwargs["cont"], prefix=kwargs.get("prefix", "ostrich_4d"))
    if bk == "zarr-s3":
        return ZarrS3Store(s3_uri=kwargs["s3_uri"], client_kwargs=kwargs.get("client_kwargs"))
    if bk in ("zarr-posix", "zarr-lustre"):
        return ZarrPosixStore(root_path=kwargs["zarr_path"])
    raise ValueError(f"Unknown storage backend '{backend}'.")


__all__ = [
    "CubeSpec",
    "CubeStore",
    "StoreStats",
    "RawDaosStore",
    "ZarrDaosStore",
    "ZarrPosixStore",
    "ZarrS3Store",
    "open_cube_store",
]
