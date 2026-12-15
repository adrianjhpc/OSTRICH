#!/usr/bin/env python3
"""Compute-free 4D storage microbenchmark: raw-daos vs zarr-daos vs zarr-lustre.

Workloads (all on identical 4D float32 cube shape=(T, F, Y, X), chunks=(slab_t, 1, 256, 256)):
  M1 (write)     : MPI-parallel chunk-disjoint (slab_t, 1, ny, nx) slab writes (no MS/ducc0)
  M2 (read-tiles): Full-cube 4D-transposed read across (n_time, 1, tile, tile) spatial tiles
  M3 (cutouts)   : 15 deterministic scattered (n_time, n_freq, 128, 128) 4D cutouts on rank 0
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import inspect
import os
import resource
import time
from pathlib import Path

from mpi4py import MPI
import numpy as np
import zarr
from zarr.storage import LocalStore

from ostrich.storage.daos_raw_backend import DAOSRawCube, _ensure_external_zarr_daos

try:
    _ensure_external_zarr_daos()
    from zarr_daos import DAOSArrayStore
except ImportError:
    DAOSArrayStore = None


def _node_rss_gib(comm: MPI.Comm) -> tuple[float, float]:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
    max_rank = float(comm.allreduce(rss, op=MPI.MAX))
    node_comm = comm.Split_type(MPI.COMM_TYPE_SHARED)
    node_sum = float(node_comm.allreduce(rss, op=MPI.SUM))
    node_comm.Free()
    return max_rank, float(comm.allreduce(node_sum, op=MPI.MAX))


def _open_store(args: argparse.Namespace, read_only: bool):
    if args.backend == "raw-daos":
        if not args.cont:
            raise ValueError("--cont is required for raw-daos")
        bands = [
            DAOSRawCube(pool=args.pool, cont=args.cont, prefix=f"{args.prefix}_b{fi}", read_only=read_only)
            for fi in range(args.n_freq)
        ]
        return None, bands
    if args.backend == "zarr-daos":
        if DAOSArrayStore is None:
            raise RuntimeError("zarr_daos is not importable")
        if not args.cont:
            raise ValueError("--cont is required for zarr-daos")
        return DAOSArrayStore(pool=args.pool, cont=args.cont, prefix=args.prefix, read_only=read_only), None
    if args.zarr_path is None:
        raise ValueError("--zarr-path is required for zarr-lustre")
    return LocalStore(str(args.zarr_path)), None


def _close_store(args: argparse.Namespace, store, raw_bands) -> None:
    if raw_bands is not None:
        for rb in raw_bands:
            rb.close()
    if store is not None and args.backend == "zarr-daos":
        store.close()


def _create_zarr_array(store, shape: tuple[int, ...], chunks: tuple[int, ...], compress: bool, shard_slab: bool = False):
    if int(zarr.__version__.split(".")[0]) >= 3:
        kw = dict(store=store, name="residual_4d", shape=shape, chunks=chunks, dtype="float32", overwrite=True)
        if shard_slab:
            kw["shards"] = (chunks[0], 1, shape[2], shape[3])
        if not compress:
            kw["compressors"] = []
        return zarr.create_array(**kw)
    if shard_slab:
        raise RuntimeError(f"--shard-slab requires Zarr v3 (found {zarr.__version__})")
    kw = dict(store=store, path="residual_4d", mode="w", shape=shape, chunks=chunks, dtype="float32")
    if not compress:
        kw["compressor"] = None
    return zarr.open_array(**kw)


def _drop_lustre_cache(comm: MPI.Comm, zarr_path: Path) -> None:
    t0 = time.perf_counter()
    nc = comm.Split_type(MPI.COMM_TYPE_SHARED)
    nr, ns = nc.Get_rank(), nc.Get_size()
    if nr == 0: os.sync()
    nc.Barrier(); comm.Barrier()
    files = comm.bcast([str(p) for p in zarr_path.rglob('*') if p.is_file()] if comm.Get_rank() == 0 else None, root=0)
    def _ev(fp: str) -> None:
        fd = os.open(fp, os.O_RDONLY)
        try: os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally: os.close(fd)
    with ThreadPoolExecutor(max_workers=8) as ex: list(ex.map(_ev, files[nr::ns]))
    nc.Free(); comm.Barrier()
    if comm.Get_rank() == 0:
        print(f"[MICRO_CACHE] evicted {len(files)} files/node via POSIX_FADV_DONTNEED in {time.perf_counter()-t0:.2f}s", flush=True)


def _phase_write(comm: MPI.Comm, args: argparse.Namespace) -> None:
    rank, size = comm.Get_rank(), comm.Get_size()
    shape = (args.n_time, args.n_freq, args.ny, args.nx)
    chunks = (args.slab_t, 1, args.spatial_chunk, args.spatial_chunk)
    cube_gib = (args.n_time * args.n_freq * args.ny * args.nx * 4) / (1024.0**3)

    store, raw_bands = _open_store(args, read_only=False)
    try:
        comm.Barrier()
        t_open0 = time.perf_counter()
        if raw_bands is None:
            err = None
            if rank == 0:
                try:
                    _create_zarr_array(store, shape, chunks, compress=args.compress, shard_slab=args.shard_slab)
                except Exception as exc:
                    err = f'{type(exc).__name__}: {exc}'
            err = comm.bcast(err, root=0)
            if err:
                raise RuntimeError(err)
            comm.Barrier()
            arr = zarr.open_array(store=store, path="residual_4d", mode="r+")
        else:
            arr = None
        comm.Barrier()
        t_open = time.perf_counter() - t_open0

        slabs = list(range(0, args.n_time, args.slab_t))
        tasks = [(t0, fi) for t0 in slabs for fi in range(args.n_freq)]
        my_tasks = tasks[rank::size]
        rng_w = np.random.default_rng(1000 + rank)
        base_buf = rng_w.standard_normal((args.slab_t, args.ny, args.nx), dtype=np.float32)
        base_buf[0, 0, 0] = np.float32(1.0 + 0.001 * rank)

        def _write_one(task: tuple[int, int]) -> tuple[float, int]:
            t0, fi = task
            t1 = min(t0 + args.slab_t, args.n_time)
            buf = base_buf[: t1 - t0]
            retries = 0
            tw0 = time.perf_counter()
            for attempt in range(3):
                try:
                    if raw_bands is not None:
                        raw_bands[fi].write_slab(buf, t_offset=t0)
                    else:
                        arr[t0:t1, fi, :, :] = buf
                    break
                except Exception:
                    retries += 1
                    if attempt == 2:
                        raise
                    time.sleep(0.2 * (attempt + 1))
            return time.perf_counter() - tw0, retries

        comm.Barrier()
        t0 = time.perf_counter()
        if args.write_workers > 1:
            with ThreadPoolExecutor(max_workers=args.write_workers) as ex:
                res = list(ex.map(_write_one, my_tasks))
        else:
            res = [_write_one(t) for t in my_tasks]
        comm.Barrier()
        wall = time.perf_counter() - t0

        w_sum = float(comm.allreduce(sum(r[0] for r in res), op=MPI.SUM))
        retries = int(comm.allreduce(sum(r[1] for r in res), op=MPI.SUM))
        rss_r, rss_n = _node_rss_gib(comm)
        if rank == 0:
            print(
                f"[MICRO_SUMMARY] phase=write backend={args.backend} ranks={size} workers={args.write_workers} "
                f"open={t_open:.3f}s | wall={wall:.3f}s ({cube_gib:.2f} GiB, {cube_gib / max(wall, 1e-6):.2f} GiB/s) | "
                f"io_sum={w_sum:.1f}s | retries={retries} | max_rss={rss_r:.1f} GiB/rank ({rss_n:.1f} GiB/node)",
                flush=True,
            )
    finally:
        _close_store(args, store, raw_bands)


def _phase_read(comm: MPI.Comm, args: argparse.Namespace) -> None:
    rank, size = comm.Get_rank(), comm.Get_size()
    nt, nf, ny, nx, ts = args.n_time, args.n_freq, args.ny, args.nx, args.tile_size
    cube_gib = (nt * nf * ny * nx * 4) / (1024.0**3)

    if args.backend == 'zarr-lustre' and args.drop_cache and args.zarr_path is not None:
        _drop_lustre_cache(comm, args.zarr_path)
    store, raw_bands = _open_store(args, read_only=True)
    try:
        comm.Barrier()
        t_open0 = time.perf_counter()
        arr = None if raw_bands is not None else zarr.open_array(store=store, path="residual_4d", mode="r")
        comm.Barrier()
        t_open = time.perf_counter() - t_open0

        tiles = [(y0, min(y0 + ts, ny), x0, min(x0 + ts, nx)) for y0 in range(0, ny, ts) for x0 in range(0, nx, ts)]
        items = [(fi, box) for fi in range(nf) for box in tiles]
        my_items = items[rank::size]

        def _read_tile(item: tuple[int, tuple[int, int, int, int]]) -> tuple[float, int, float]:
            fi, (y0, y1, x0, x1) = item
            retries = 0
            tr0 = time.perf_counter()
            for attempt in range(3):
                try:
                    if raw_bands is not None:
                        yc, xc, h = (y0 + y1) // 2, (x0 + x1) // 2, (y1 - y0) // 2
                        tile = raw_bands[fi].read_cutouts((nt, ny, nx), [(yc, xc)], half=h, workers=1)[0]
                    else:
                        tile = np.asarray(arr[:, fi, y0:y1, x0:x1], dtype=np.float32)
                    break
                except Exception:
                    retries += 1
                    if attempt == 2:
                        raise
                    time.sleep(0.2 * (attempt + 1))
            return time.perf_counter() - tr0, retries, float(tile[0, 0, 0])

        comm.Barrier()
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=args.read_workers) as ex:
            res = list(ex.map(_read_tile, my_items))
        comm.Barrier()
        wall_tiles = time.perf_counter() - t0
        io_sum = float(comm.allreduce(sum(r[0] for r in res), op=MPI.SUM))
        retries = int(comm.allreduce(sum(r[1] for r in res), op=MPI.SUM))
        cksum = float(comm.allreduce(sum(r[2] for r in res), op=MPI.SUM))
        rss_r, rss_n = _node_rss_gib(comm)
        if rank == 0:
            print(
                f"[MICRO_SUMMARY] phase=read-tiles backend={args.backend} ranks={size} workers={args.read_workers} "
                f"open={t_open:.3f}s | wall={wall_tiles:.3f}s ({cube_gib:.2f} GiB, {cube_gib / max(wall_tiles, 1e-6):.2f} GiB/s) | "
                f"io_sum={io_sum:.1f}s | retries={retries} | cksum={cksum:.1f} | max_rss={rss_r:.1f} GiB/rank ({rss_n:.1f} GiB/node)",
                flush=True,
            )
        _run_cutouts(comm, args, arr, raw_bands)
    finally:
        _close_store(args, store, raw_bands)


def _run_cutouts(comm: MPI.Comm, args: argparse.Namespace, arr, raw_bands) -> None:
    nt, nf, ny, nx, h = args.n_time, args.n_freq, args.ny, args.nx, args.cutout_half
    if comm.Get_rank() == 0 and args.n_cutouts > 0:
        rng = np.random.default_rng(42)
        pad = max(h, min(384, ny // 4, nx // 4))
        coords = [(int(rng.integers(pad, ny - pad)), int(rng.integers(pad, nx - pad))) for _ in range(args.n_cutouts)]
        cut_gib = (args.n_cutouts * nt * nf * (2 * h) ** 2 * 4) / (1024.0**3)
        tc0 = time.perf_counter()
        if raw_bands is not None:
            per_b = DAOSRawCube.read_cutouts_4d(
                raw_bands, (nt, ny, nx), coords, half=h, workers_per_band=max(2, args.cutout_workers // 2)
            )
            ck_c = sum(float(per_b[fi][ci][0, 0, 0]) for fi in range(nf) for ci in range(len(coords)))
        else:
            ck_c = sum(
                float(np.asarray(arr[:, :, cy - h : cy + h, cx - h : cx + h], dtype=np.float32)[0, 0, 0, 0])
                for cy, cx in coords
            )
        wall_cut = time.perf_counter() - tc0
        print(
            f"[MICRO_SUMMARY] phase=cutouts backend={args.backend} ranks=1 workers={args.cutout_workers} "
            f"n_cutouts={args.n_cutouts} | wall={wall_cut:.3f}s ({cut_gib:.2f} GiB, {cut_gib / max(wall_cut, 1e-6):.2f} GiB/s) | "
            f"cksum={ck_c:.1f}",
            flush=True,
        )
    comm.Barrier()


def main() -> None:
    p = argparse.ArgumentParser(description="OSTRICH compute-free 4D storage I/O microbenchmark")
    p.add_argument("--backend", required=True, choices=["raw-daos", "zarr-daos", "zarr-lustre"])
    p.add_argument("--phase", default="all", choices=["all", "write", "read"])
    p.add_argument("--pool", default="tutorial")
    p.add_argument("--cont", default=None)
    p.add_argument("--prefix", default="micro_4d")
    p.add_argument("--zarr-path", type=Path, default=None)
    p.add_argument("--n-time", type=int, default=1800)
    p.add_argument("--slab-t", type=int, default=40)
    p.add_argument("--n-freq", type=int, default=8)
    p.add_argument("--ny", type=int, default=3584)
    p.add_argument("--nx", type=int, default=3584)
    p.add_argument("--spatial-chunk", type=int, default=256)
    p.add_argument("--tile-size", type=int, default=512)
    p.add_argument("--write-workers", type=int, default=1)
    p.add_argument("--read-workers", type=int, default=7)
    p.add_argument("--n-cutouts", type=int, default=15)
    p.add_argument("--cutout-half", type=int, default=64)
    p.add_argument("--cutout-workers", type=int, default=8)
    p.add_argument("--compress", action="store_true")
    p.add_argument("--shard-slab", action="store_true")
    p.add_argument("--drop-cache", action="store_true")
    args = p.parse_args()

    comm = MPI.COMM_WORLD
    if args.phase in ("all", "write"):
        _phase_write(comm, args)
    if args.phase in ("all", "read"):
        _phase_read(comm, args)


if __name__ == "__main__":
    main()
