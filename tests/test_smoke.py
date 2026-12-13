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


class TestOstrichSmoke(unittest.TestCase):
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


    def test_scan_local_and_update_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db = tmp_path / "ledger.db"
            fake_ms = tmp_path / "scienceData.EMU_2129-04B.SB75059.beam20.ms"
            fake_ms.mkdir()
            cands = tmp_path / "candidates.csv"
            cands.write_text("rank,chi2,coord_icrs\n1,9.42,21h29m00s -04d00m00s\n")

            # Dry-run scan-local should print both Stage 0 and Stage 1+2 sbatch commands
            res = subprocess.run(
                [
                    sys.executable, "-m", "ostrich.cli", "--db", str(db),
                    "scan-local", "--ms", str(fake_ms), "--keep-scratch", "--dry-run",
                ],
                check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            self.assertIn("Stage 0", res.stdout)
            self.assertIn("Stage 1+2", res.stdout)

            # Insert a row and update it via `ostrich update-state`
            from ostrich.ledger import connect, utc_now
            conn = connect(db)
            now = utc_now()
            conn.execute(
                "INSERT INTO scans (scan_key, telescope, obs_id, sub_id, status, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                ("SB75059_beam20", "askap", "75059", "beam20", "QUEUED", now, now),
            )
            conn.commit()
            conn.close()

            subprocess.run(
                [
                    sys.executable, "-m", "ostrich.cli", "--db", str(db),
                    "update-state", "--scan-key", "SB75059_beam20", "--status", "DONE",
                    "--n-time", "1800", "--s1-wall", "252", "--s2-wall", "50", "--e2e-wall", "343",
                    "--candidates-csv", str(cands),
                ],
                check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )

            st = subprocess.run(
                [sys.executable, "-m", "ostrich.cli", "--db", str(db), "status"],
                check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            self.assertIn("SB75059_beam20", st.stdout)
            self.assertIn("DONE", st.stdout)
            self.assertIn("9.42", st.stdout)


    def test_vet_offline_triage(self) -> None:
        from ostrich.vet import vet_results_dir

        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp) / "askap" / "75059" / "beam99"
            rdir.mkdir(parents=True)
            (rdir / "candidates.csv").write_text(
                "rank,subband,bands_hit,y,x,ra_deg,dec_deg,coord_icrs,chi2,peak_flux_mjy,peak_t_idx\n"
                "1,0,4,1792,1792,322.000,-4.500,21h28m00s -04d30m00s,6.20,25.0,500\n"
                "2,0,2,200,3350,322.410,-5.500,21h29m38s -05d30m00s,4.10,18.0,200\n"
                "3,1,1,1500,1500,322.100,-4.700,21h28m24s -04d42m00s,2.10,11.0,100\n"
            )
            res = vet_results_dir(rdir, telescope="askap", online=False)
            self.assertEqual(res.total_candidates, 3)
            self.assertEqual(res.n_alerts, 1)
            self.assertEqual(res.top_verdict, "TRANSIENT_ALERT")
            self.assertTrue(res.vetted_csv.exists())
            self.assertTrue(res.summary_md.exists())
            md = res.summary_md.read_text()
            self.assertIn("TRANSIENT_ALERT", md)
            self.assertIn("ARTIFACT_EDGE", md)
            self.assertIn("NOISE_FLOOR", md)


    def test_profile_env_exports(self) -> None:
        for tel in ("askap", "meerkat", "vla", "lofar"):
            res = subprocess.run(
                [sys.executable, "-m", "ostrich.cli", "profile", "env", tel],
                check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            self.assertIn(f"PROF_TELESCOPE={tel}", res.stdout)
            self.assertIn("PROF_WSCLEAN_ARGS=(", res.stdout)
            # Validate shell syntax of emitted exports directly with bash -n
            subprocess.run(["bash", "-n"], input=res.stdout, check=True, text=True)
            if tel == "lofar":
                self.assertIn("-multiscale", res.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
