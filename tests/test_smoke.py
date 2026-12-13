"""Smoke tests verifying standalone packaging, zarr-DAOS decoupling, profiles, and CubeStore I/O."""
from __future__ import annotations

import builtins
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ostrich.config import list_profiles, load_profile
from ostrich.storage import CubeSpec, open_cube_store


class TestOspreySmoke(unittest.TestCase):
    def test_profiles_valid(self) -> None:
        names = list_profiles()
        self.assertEqual(names, ["askap", "lofar", "meerkat", "vla"])
        for name in names:
            prof = load_profile(name)
            self.assertEqual(prof.telescope, name)
            self.assertIn("default_backend", prof.storage)
            self.assertEqual(len(prof.storage["chunk_shape"]), 4)

    def test_zarr_daos_is_decoupled(self) -> None:
        """Ensure ostrich core, storage, and stage1/stage2 import cleanly without zarr_daos."""
        real_import = builtins.__import__

        def block_zarr_daos(name, *args, **kwargs):
            if name == "zarr_daos" or name.startswith("zarr_daos."):
                raise ImportError("Simulated absence of external zarr-DAOS")
            return real_import(name, *args, **kwargs)

        builtins.__import__ = block_zarr_daos
        try:
            import ostrich.archives  # noqa: F401
            import ostrich.cli  # noqa: F401
            import ostrich.stages.stage0_model  # noqa: F401
            import ostrich.stages.stage1_image  # noqa: F401
            import ostrich.stages.stage2_search  # noqa: F401
            import ostrich.storage  # noqa: F401
        finally:
            builtins.__import__ = real_import

    def test_zarr_posix_roundtrip(self) -> None:
        spec = CubeSpec(shape=(8, 2, 32, 32), chunk_shape=(4, 1, 16, 16), dtype="float32")
        with tempfile.TemporaryDirectory() as tmp:
            store = open_cube_store("zarr-posix", zarr_path=Path(tmp) / "test_cube")
            store.create(spec)
            slab0 = np.arange(4 * 32 * 32, dtype=np.float32).reshape(4, 32, 32)
            slab1 = slab0 + 1000.0
            store.write_slab_band(slice(0, 4), freq_idx=0, data=slab0)
            store.write_slab_band(slice(4, 8), freq_idx=0, data=slab1)
            store.write_slab_band(slice(0, 4), freq_idx=1, data=slab0 * 2.0)
            store.write_slab_band(slice(4, 8), freq_idx=1, data=slab1 * 2.0)
            store.close()

            reader = open_cube_store("zarr-posix", zarr_path=Path(tmp) / "test_cube")
            reader.open("r")
            tile = reader.read_spatial_tile(freq_idx=0, y_slice=slice(8, 24), x_slice=slice(8, 24))
            self.assertEqual(tile.shape, (8, 16, 16))
            np.testing.assert_allclose(tile[:4], slab0[:, 8:24, 8:24])
            np.testing.assert_allclose(tile[4:], slab1[:, 8:24, 8:24])

            cut = reader.read_cutout_4d(y_slice=slice(4, 12), x_slice=slice(4, 12))
            self.assertEqual(cut.shape, (8, 2, 8, 8))
            np.testing.assert_allclose(cut[:4, 1], slab0[:, 4:12, 4:12] * 2.0)
            reader.destroy()

    def test_cli_entrypoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "smoke.db"
            for cmd in (
                [sys.executable, "-m", "ostrich.cli", "--version"],
                [sys.executable, "-m", "ostrich.cli", "profile", "list"],
                [sys.executable, "-m", "ostrich.cli", "profile", "show", "meerkat"],
                [sys.executable, "-m", "ostrich.cli", "--db", str(db), "status"],
            ):
                subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
