from __future__ import annotations
import ctypes
import os
import queue
import numpy as np
def _ensure_external_zarr_daos() -> None:
    import os, sys
    from pathlib import Path
    for var in ("OSTRICH_ZARR_DAOS_PATH", "OSPREY_ZARR_DAOS_PATH"):
        ext = os.environ.get(var)
        if ext and Path(ext).exists() and ext not in sys.path:
            sys.path.insert(0, ext)

_ZARR_DAOS_IMPORT_ERR = None
try:
    _ensure_external_zarr_daos()
    from zarr_daos.libdaos_store import DAOSArrayStore, _CTX, ffi
except ImportError as _exc:
    DAOSArrayStore = None
    _CTX = None
    ffi = None
    _ZARR_DAOS_IMPORT_ERR = _exc


class DAOSRawCube:
    """3D-tiled (40, 256, 256) OC_S1 DAOS array backend (no Zarr) for 3D float32 cubes."""

    def __init__(
        self,
        pool: str,
        cont: str,
        prefix: str,
        read_only: bool = False,
        tile_shape: tuple[int, int, int] = (40, 256, 256),
    ):
        if DAOSArrayStore is None:
            raise ImportError(
                'DAOSRawCube requires libdaos bindings from zarr-DAOS. '
                'Install zarr-DAOS or set OSTRICH_ZARR_DAOS_PATH=/path/to/zarr-DAOS.'
            ) from _ZARR_DAOS_IMPORT_ERR
        self._store = DAOSArrayStore(pool=pool, cont=cont, prefix=prefix, read_only=read_only)
        if hasattr(self._store, "_ensure_open_sync"):
            self._store._ensure_open_sync()
        self._prefix = self._store._full_key("raw_tile")
        self._tile_shape = tile_shape
        self._oc_s1 = getattr(ffi, "OC_S1", None) or ffi.libdaos.daos_oclass_name2id(b"S1")

    def close(self) -> None:
        self._store.close()

    def _open_tile_local(self, ti: int, yi: int, xi: int, mode: int) -> ffi.daos_handle_t:
        aoh = ffi.daos_handle_t(ffi.DAOS_HDL_INVAL)
        ffi.check_rc(
            ffi.libdaos.daos_array_open_with_attr(
                _CTX.coh, self._tile_oid(ti, yi, xi), ffi.DAOS_TX_NONE, mode,
                1, self._store.stripe_size, ctypes.byref(aoh), None,
            ),
            "daos_array_open_with_attr",
        )
        return aoh

    def _tile_oid(self, ti: int, yi: int, xi: int):
        return ffi.make_oid(
            _CTX.coh, f"{self._prefix}:{ti}_{yi}_{xi}", ffi.DAOS_OT_ARRAY_BYTE, self._oc_s1
        )

    def _all_tiles(self, shape: tuple[int, int, int]) -> list[tuple[int, int, int, int, int, int, int, int, int]]:
        t_tot, ny, nx = shape
        ct, cy, cx = self._tile_shape
        tiles = []
        for ti, t0 in enumerate(range(0, t_tot, ct)):
            t1 = min(t0 + ct, t_tot)
            for yi, y0 in enumerate(range(0, ny, cy)):
                y1 = min(y0 + cy, ny)
                for xi, x0 in enumerate(range(0, nx, cx)):
                    x1 = min(x0 + cx, nx)
                    tiles.append((ti, yi, xi, t0, t1, y0, y1, x0, x1))
        return tiles

    def write_cube(self, cube: np.ndarray, batch_size: int = 8) -> None:
        """Write a (T, Y, X) float32 cube as independent (40, 256, 256) OC_S1 DAOS arrays."""
        self.write_slab(cube, t_offset=0, batch_size=batch_size)

    def write_slab(self, cube: np.ndarray, t_offset: int = 0, batch_size: int = 8) -> None:
        """Write a (dT, Y, X) float32 slab starting at time index t_offset as OC_S1 DAOS arrays."""
        tt = getattr(self, "_tile_shape", getattr(self, "tile_shape", (40, 256, 256)))[0]
        if t_offset % tt != 0:
            raise ValueError(f"t_offset={t_offset} must be a multiple of tile_t={tt}")
        ti_base = t_offset // tt
        tiles = [
            (ti_base + ti, yi, xi, t0, t1, y0, y1, x0, x1)
            for (ti, yi, xi, t0, t1, y0, y1, x0, x1) in self._all_tiles(cube.shape)
        ]
        if not tiles:
            return

        def _write_shard(shard) -> None:
            eqh = self._store._get_thread_eq()
            for b0 in range(0, len(shard), batch_size):
                batch = shard[b0 : b0 + batch_size]
                m = len(batch)
                events = (ffi.daos_event_t * m)()
                rgs = (ffi.daos_range_t * m)()
                iovs = (ffi.d_iov_t * m)()
                sgls = (ffi.d_sg_list_t * m)()
                iods = (ffi.daos_array_iod_t * m)()
                bufs = []
                inited = [False] * m
                aohs = []
                try:
                    for i, (ti, yi, xi, t0, t1, y0, y1, x0, x1) in enumerate(batch):
                        buf = np.ascontiguousarray(cube[t0:t1, y0:y1, x0:x1])
                        bufs.append(buf)
                        aoh = self._open_tile_local(ti, yi, xi, ffi.DAOS_OO_RW)
                        aohs.append(aoh)

                        ffi.check_rc(ffi.libdaos.daos_event_init(ctypes.byref(events[i]), eqh, None), "event_init")
                        inited[i] = True
                        nbytes = buf.nbytes
                        iovs[i].iov_buf = ctypes.c_void_p(buf.ctypes.data)
                        iovs[i].iov_buf_len = nbytes
                        iovs[i].iov_len = nbytes
                        sgls[i].sg_nr = 1
                        sgls[i].sg_nr_out = 0
                        sgls[i].sg_iovs = ctypes.pointer(iovs[i])
                        rgs[i].rg_idx = 0
                        rgs[i].rg_len = nbytes
                        iods[i].arr_nr = 1
                        iods[i].arr_rgs = ctypes.pointer(rgs[i])
                        iods[i].arr_nr_short_read = 0
                        iods[i].arr_nr_read = 0

                        ffi.check_rc(
                            ffi.libdaos.daos_array_write(
                                aoh, ffi.DAOS_TX_NONE, ctypes.byref(iods[i]), ctypes.byref(sgls[i]), ctypes.byref(events[i])
                            ),
                            "raw_tile_write",
                        )

                    ev_ptrs = (ctypes.POINTER(ffi.daos_event_t) * m)()
                    completed = 0
                    while completed < m:
                        rc = ffi.libdaos.daos_eq_poll(eqh, 1, ffi.DAOS_EQ_WAIT, m - completed, ev_ptrs)
                        if rc < 0:
                            ffi.check_rc(rc, "daos_eq_poll(raw_tile_write)")
                        for j in range(rc):
                            ffi.check_rc(ev_ptrs[j].contents.ev_error, "raw_tile_write_completion")
                        completed += rc
                finally:
                    for i in range(m):
                        if inited[i]:
                            ffi.libdaos.daos_event_fini(ctypes.byref(events[i]))
                    for aoh in aohs:
                        ffi.libdaos.daos_array_close(aoh, None)

        executor = self._store._ensure_executor()
        n_shards = min(self._store._effective_workers(), len(tiles))
        futs = [executor.submit(_write_shard, tiles[s::n_shards]) for s in range(n_shards)]
        for f in futs:
            f.result()

    def read_cube(self, shape: tuple[int, int, int], dtype=np.float32, batch_size: int = 8) -> np.ndarray:
        """Read full (T, Y, X) cube from 3D-tiled OC_S1 DAOS arrays."""
        out = np.empty(shape, dtype=dtype)
        tiles = self._all_tiles(shape)

        def _read_shard(shard) -> None:
            eqh = self._store._get_thread_eq()
            for b0 in range(0, len(shard), batch_size):
                batch = shard[b0 : b0 + batch_size]
                m = len(batch)
                events = (ffi.daos_event_t * m)()
                rgs = (ffi.daos_range_t * m)()
                iovs = (ffi.d_iov_t * m)()
                sgls = (ffi.d_sg_list_t * m)()
                iods = (ffi.daos_array_iod_t * m)()
                bufs = []
                inited = [False] * m
                aohs = []
                try:
                    for i, (ti, yi, xi, t0, t1, y0, y1, x0, x1) in enumerate(batch):
                        buf = np.empty((t1 - t0, y1 - y0, x1 - x0), dtype=dtype)
                        bufs.append(buf)
                        aoh = self._open_tile_local(ti, yi, xi, ffi.DAOS_OO_RO)
                        aohs.append(aoh)

                        ffi.check_rc(ffi.libdaos.daos_event_init(ctypes.byref(events[i]), eqh, None), "event_init")
                        inited[i] = True
                        nbytes = buf.nbytes
                        iovs[i].iov_buf = ctypes.c_void_p(buf.ctypes.data)
                        iovs[i].iov_buf_len = nbytes
                        iovs[i].iov_len = nbytes
                        sgls[i].sg_nr = 1
                        sgls[i].sg_nr_out = 0
                        sgls[i].sg_iovs = ctypes.pointer(iovs[i])
                        rgs[i].rg_idx = 0
                        rgs[i].rg_len = nbytes
                        iods[i].arr_nr = 1
                        iods[i].arr_rgs = ctypes.pointer(rgs[i])
                        iods[i].arr_nr_short_read = 0
                        iods[i].arr_nr_read = 0

                        ffi.check_rc(
                            ffi.libdaos.daos_array_read(
                                aoh, ffi.DAOS_TX_NONE, ctypes.byref(iods[i]), ctypes.byref(sgls[i]), ctypes.byref(events[i])
                            ),
                            "raw_tile_read",
                        )

                    ev_ptrs = (ctypes.POINTER(ffi.daos_event_t) * m)()
                    completed = 0
                    while completed < m:
                        rc = ffi.libdaos.daos_eq_poll(eqh, 1, ffi.DAOS_EQ_WAIT, m - completed, ev_ptrs)
                        if rc < 0:
                            ffi.check_rc(rc, "daos_eq_poll(raw_tile_read)")
                        for j in range(rc):
                            ffi.check_rc(ev_ptrs[j].contents.ev_error, "raw_tile_read_completion")
                        completed += rc

                    for i, (_, _, _, t0, t1, y0, y1, x0, x1) in enumerate(batch):
                        out[t0:t1, y0:y1, x0:x1] = bufs[i]
                finally:
                    for i in range(m):
                        if inited[i]:
                            ffi.libdaos.daos_event_fini(ctypes.byref(events[i]))
                    for aoh in aohs:
                        ffi.libdaos.daos_array_close(aoh, None)

        executor = self._store._ensure_executor()
        n_shards = min(self._store._effective_workers(), len(tiles))
        futs = [executor.submit(_read_shard, tiles[s::n_shards]) for s in range(n_shards)]
        for f in futs:
            f.result()
        return out

    def read_cutouts(
        self,
        shape: tuple[int, int, int],
        coords: list[tuple[int, int]],
        half: int = 64,
        dtype=np.float32,
        batch_size: int = 4,
        workers: int = 8,
    ) -> list[np.ndarray]:
        """Read deduplicated 3D tiles with dynamic work-stealing and overlapped in-worker slicing."""
        if not coords:
            return []
        t_tot, ny, nx = shape
        ct, cy_sz, cx_sz = self._tile_shape
        win = 2 * half
        n_t = (t_tot + ct - 1) // ct

        batch_size = int(os.environ.get("RAW_CUTOUT_BATCH", batch_size))
        n_workers = int(os.environ.get("RAW_CUTOUT_WORKERS", workers))

        cutouts = [np.empty((t_tot, win, win), dtype=dtype) for _ in coords]

        # Map each unique tile to its dimensions and the list of candidate slices it populates
        tile_specs: dict[tuple[int, int, int], tuple[int, int, int]] = {}
        tile_targets: dict[tuple[int, int, int], list[tuple[int, int, int, int, int, int, int, int, int, int, int]]] = {}

        for ci, (cy, cx) in enumerate(coords):
            y0, y1 = cy - half, cy + half
            x0, x1 = cx - half, cx + half
            for yi in range(y0 // cy_sz, (y1 - 1) // cy_sz + 1):
                ty0, ty1 = yi * cy_sz, min((yi + 1) * cy_sz, ny)
                oy0, oy1 = max(y0, ty0), min(y1, ty1)
                for xi in range(x0 // cx_sz, (x1 - 1) // cx_sz + 1):
                    tx0, tx1 = xi * cx_sz, min((xi + 1) * cx_sz, nx)
                    ox0, ox1 = max(x0, tx0), min(x1, tx1)
                    for ti in range(n_t):
                        tt0, tt1 = ti * ct, min((ti + 1) * ct, t_tot)
                        key = (ti, yi, xi)
                        tile_specs[key] = (tt1 - tt0, ty1 - ty0, tx1 - tx0)
                        tile_targets.setdefault(key, []).append(
                            (ci, tt0, tt1, oy0 - y0, oy1 - y0, ox0 - x0, ox1 - x0, oy0 - ty0, oy1 - ty0, ox0 - tx0, ox1 - tx0)
                        )

        tile_list = [(k, tile_specs[k], tile_targets[k]) for k in tile_specs]
        n_shards = min(n_workers, len(tile_list))

        work_q: queue.SimpleQueue = queue.SimpleQueue()
        for b0 in range(0, len(tile_list), batch_size):
            work_q.put(tile_list[b0 : b0 + batch_size])

        def _fetch_and_slice_worker() -> None:
            eqh = self._store._get_thread_eq()
            while True:
                try:
                    batch = work_q.get_nowait()
                except queue.Empty:
                    break
                m = len(batch)
                events = (ffi.daos_event_t * m)()
                rgs = (ffi.daos_range_t * m)()
                iovs = (ffi.d_iov_t * m)()
                sgls = (ffi.d_sg_list_t * m)()
                iods = (ffi.daos_array_iod_t * m)()
                bufs = []
                inited = [False] * m
                aohs = []
                try:
                    for i, ((ti, yi, xi), tshape, targets) in enumerate(batch):
                        buf = np.empty(tshape, dtype=dtype)
                        bufs.append((buf, targets))
                        aoh = self._open_tile_local(ti, yi, xi, ffi.DAOS_OO_RO)
                        aohs.append(aoh)

                        ffi.check_rc(ffi.libdaos.daos_event_init(ctypes.byref(events[i]), eqh, None), "event_init")
                        inited[i] = True
                        nbytes = buf.nbytes
                        iovs[i].iov_buf = ctypes.c_void_p(buf.ctypes.data)
                        iovs[i].iov_buf_len = nbytes
                        iovs[i].iov_len = nbytes
                        sgls[i].sg_nr = 1
                        sgls[i].sg_nr_out = 0
                        sgls[i].sg_iovs = ctypes.pointer(iovs[i])
                        rgs[i].rg_idx = 0
                        rgs[i].rg_len = nbytes
                        iods[i].arr_nr = 1
                        iods[i].arr_rgs = ctypes.pointer(rgs[i])
                        iods[i].arr_nr_short_read = 0
                        iods[i].arr_nr_read = 0

                        ffi.check_rc(
                            ffi.libdaos.daos_array_read(
                                aoh, ffi.DAOS_TX_NONE, ctypes.byref(iods[i]), ctypes.byref(sgls[i]), ctypes.byref(events[i])
                            ),
                            "raw_cutout_tile_read",
                        )

                    ev_ptrs = (ctypes.POINTER(ffi.daos_event_t) * m)()
                    completed = 0
                    while completed < m:
                        rc = ffi.libdaos.daos_eq_poll(eqh, 1, ffi.DAOS_EQ_WAIT, m - completed, ev_ptrs)
                        if rc < 0:
                            ffi.check_rc(rc, "daos_eq_poll(raw_cutout_tile)")
                        for j in range(rc):
                            ffi.check_rc(ev_ptrs[j].contents.ev_error, "raw_cutout_tile_completion")
                        completed += rc

                    for buf, targets in bufs:
                        for ci, tt0, tt1, dy0, dy1, dx0, dx1, sy0, sy1, sx0, sx1 in targets:
                            cutouts[ci][tt0:tt1, dy0:dy1, dx0:dx1] = buf[:, sy0:sy1, sx0:sx1]
                finally:
                    for i in range(m):
                        if inited[i]:
                            ffi.libdaos.daos_event_fini(ctypes.byref(events[i]))
                    for aoh in aohs:
                        ffi.libdaos.daos_array_close(aoh, None)

        executor = self._store._ensure_executor()
        futs = [executor.submit(_fetch_and_slice_worker) for _ in range(n_shards)]
        for f in futs:
            f.result()

        return cutouts
