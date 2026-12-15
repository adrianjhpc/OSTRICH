from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import ctypes
import os
import queue
import numpy as np


def _ensure_external_zarr_daos() -> None:
    import sys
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
    """3D-tiled (40, 256, 256) DAOS array backend with sliding-window async EQ."""

    def __init__(
        self, pool: str, cont: str, prefix: str, read_only: bool = False,
        tile_shape: tuple[int, int, int] = (40, 256, 256), oclass: str | None = None,
    ):
        if DAOSArrayStore is None:
            raise ImportError(
                "DAOSRawCube requires libdaos bindings from zarr-DAOS. "
                "Install zarr-DAOS or set OSTRICH_ZARR_DAOS_PATH=/path/to/zarr-DAOS."
            ) from _ZARR_DAOS_IMPORT_ERR
        self._store = DAOSArrayStore(pool=pool, cont=cont, prefix=prefix, read_only=read_only)
        if hasattr(self._store, "_ensure_open_sync"):
            self._store._ensure_open_sync()
        self._prefix = self._store._full_key("raw_tile")
        self._tile_shape = tile_shape
        oc = (oclass or os.environ.get("RAW_DAOS_OCLASS", "S1")).strip().upper()
        self._oclass_name = oc
        self._oc_s1 = getattr(ffi, f"OC_{oc}", None) or ffi.libdaos.daos_oclass_name2id(oc.encode())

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
        return ffi.make_oid(_CTX.coh, f"{self._prefix}:{ti}_{yi}_{xi}", ffi.DAOS_OT_ARRAY_BYTE, self._oc_s1)

    def _all_tiles(self, shape: tuple[int, int, int]) -> list[tuple[int, int, int, int, int, int, int, int, int]]:
        t_tot, ny, nx = shape
        ct, cy, cx = self._tile_shape
        return [
            (ti, yi, xi, t0, min(t0 + ct, t_tot), y0, min(y0 + cy, ny), x0, min(x0 + cx, nx))
            for ti, t0 in enumerate(range(0, t_tot, ct))
            for yi, y0 in enumerate(range(0, ny, cy))
            for xi, x0 in enumerate(range(0, nx, cx))
        ]

    def _run_sliding_eq(self, items: list, n_w: int, inflight: int, mode: int, is_write: bool, prep_fn, done_fn) -> None:
        if not items:
            return
        work_q: queue.SimpleQueue = queue.SimpleQueue()
        for it in items:
            work_q.put(it)
        n_shards = max(1, min(n_w, len(items)))
        io_call = ffi.libdaos.daos_array_write if is_write else ffi.libdaos.daos_array_read
        tag = "raw_tile_write" if is_write else "raw_tile_read"

        def _worker() -> None:
            eqh, m = self._store._get_thread_eq(), max(1, inflight)
            events, rgs = (ffi.daos_event_t * m)(), (ffi.daos_range_t * m)()
            iovs, sgls, iods = (ffi.d_iov_t * m)(), (ffi.d_sg_list_t * m)(), (ffi.daos_array_iod_t * m)()
            ev_ptrs = (ctypes.POINTER(ffi.daos_event_t) * m)()
            addr_to_slot = {ctypes.addressof(events[i]): i for i in range(m)}
            free_slots, inited, aohs, slots = list(range(m)), [False] * m, [None] * m, [None] * m
            active = 0
            try:
                while True:
                    while free_slots:
                        try:
                            item = work_q.get_nowait()
                        except queue.Empty:
                            break
                        s = free_slots.pop()
                        ti, yi, xi, buf, payload = prep_fn(item)
                        slots[s] = (buf, payload)
                        aoh = self._open_tile_local(ti, yi, xi, mode)
                        aohs[s] = aoh
                        ffi.check_rc(ffi.libdaos.daos_event_init(ctypes.byref(events[s]), eqh, None), "event_init")
                        inited[s] = True
                        nb = buf.nbytes
                        iovs[s].iov_buf = ctypes.c_void_p(buf.ctypes.data)
                        iovs[s].iov_buf_len = nb; iovs[s].iov_len = nb
                        sgls[s].sg_nr = 1; sgls[s].sg_nr_out = 0; sgls[s].sg_iovs = ctypes.pointer(iovs[s])
                        rgs[s].rg_idx = 0; rgs[s].rg_len = nb
                        iods[s].arr_nr = 1; iods[s].arr_rgs = ctypes.pointer(rgs[s])
                        iods[s].arr_nr_short_read = 0; iods[s].arr_nr_read = 0
                        ffi.check_rc(io_call(aoh, ffi.DAOS_TX_NONE, ctypes.byref(iods[s]), ctypes.byref(sgls[s]), ctypes.byref(events[s])), tag)
                        active += 1
                    if active == 0:
                        break
                    rc = ffi.libdaos.daos_eq_poll(eqh, 1, ffi.DAOS_EQ_WAIT, active, ev_ptrs)
                    if rc < 0:
                        ffi.check_rc(rc, f"daos_eq_poll({tag})")
                    done = []
                    for j in range(rc):
                        s = addr_to_slot[ctypes.addressof(ev_ptrs[j].contents)]
                        err = ev_ptrs[j].contents.ev_error
                        ffi.libdaos.daos_event_fini(ctypes.byref(events[s])); inited[s] = False
                        ffi.libdaos.daos_array_close(aohs[s], None); aohs[s] = None
                        done.append((err, slots[s])); slots[s] = None
                        active -= 1; free_slots.append(s)
                    for err, (buf, payload) in done:
                        ffi.check_rc(err, f"{tag}_completion")
                        if done_fn is not None:
                            done_fn(buf, payload)
            finally:
                while active > 0:
                    rc = ffi.libdaos.daos_eq_poll(eqh, 1, ffi.DAOS_EQ_WAIT, active, ev_ptrs)
                    if rc <= 0:
                        break
                    active -= rc
                for i, flg in enumerate(inited):
                    if flg: ffi.libdaos.daos_event_fini(ctypes.byref(events[i]))
                for aoh in aohs:
                    if aoh is not None: ffi.libdaos.daos_array_close(aoh, None)

        ex = self._store._ensure_executor()
        for f in [ex.submit(_worker) for _ in range(n_shards)]:
            f.result()

    def write_cube(self, cube: np.ndarray, batch_size: int = 4) -> None:
        self.write_slab(cube, t_offset=0, batch_size=batch_size)

    def write_slab(self, cube: np.ndarray, t_offset: int = 0, batch_size: int = 4) -> None:
        tt = self._tile_shape[0]
        if t_offset % tt != 0:
            raise ValueError(f"t_offset={t_offset} must be a multiple of tile_t={tt}")
        ti_base = t_offset // tt
        tiles = [(ti_base + ti, yi, xi, t0, t1, y0, y1, x0, x1) for ti, yi, xi, t0, t1, y0, y1, x0, x1 in self._all_tiles(cube.shape)]
        inflight = int(os.environ.get("RAW_WRITE_INFLIGHT", batch_size))
        n_w = int(os.environ.get("RAW_WRITE_WORKERS", self._store._effective_workers()))
        self._run_sliding_eq(
            tiles, n_w, inflight, ffi.DAOS_OO_RW, True,
            lambda t: (t[0], t[1], t[2], np.ascontiguousarray(cube[t[3]:t[4], t[5]:t[6], t[7]:t[8]]), None), None,
        )

    def read_cube(self, shape: tuple[int, int, int], dtype=np.float32, batch_size: int = 4) -> np.ndarray:
        out = np.empty(shape, dtype=dtype)
        inflight = int(os.environ.get("RAW_READ_INFLIGHT", batch_size))
        n_w = int(os.environ.get("RAW_READ_WORKERS", self._store._effective_workers()))
        def _done(buf, box):
            t0, t1, y0, y1, x0, x1 = box
            out[t0:t1, y0:y1, x0:x1] = buf
        self._run_sliding_eq(
            self._all_tiles(shape), n_w, inflight, ffi.DAOS_OO_RO, False,
            lambda t: (t[0], t[1], t[2], np.empty((t[4]-t[3], t[6]-t[5], t[8]-t[7]), dtype=dtype), t[3:]), _done,
        )
        return out

    def read_cutouts(
        self, shape: tuple[int, int, int], coords: list[tuple[int, int]],
        half: int = 64, dtype=np.float32, batch_size: int = 4, workers: int = 8,
    ) -> list[np.ndarray]:
        if not coords:
            return []
        t_tot, ny, nx = shape
        ct, cy_sz, cx_sz = self._tile_shape
        win, n_t = 2 * half, (t_tot + ct - 1) // ct
        inflight = int(os.environ.get("RAW_CUTOUT_BATCH", batch_size))
        n_w = int(os.environ.get("RAW_CUTOUT_WORKERS", workers))
        cutouts = [np.empty((t_tot, win, win), dtype=dtype) for _ in coords]

        tile_specs, tile_targets = {}, {}
        for ci, (cy, cx) in enumerate(coords):
            y0, y1, x0, x1 = cy - half, cy + half, cx - half, cx + half
            for yi in range(y0 // cy_sz, (y1 - 1) // cy_sz + 1):
                ty0, ty1 = yi * cy_sz, min((yi + 1) * cy_sz, ny)
                oy0, oy1 = max(y0, ty0), min(y1, ty1)
                for xi in range(x0 // cx_sz, (x1 - 1) // cx_sz + 1):
                    tx0, tx1 = xi * cx_sz, min((xi + 1) * cx_sz, nx)
                    ox0, ox1 = max(x0, tx0), min(x1, tx1)
                    for ti in range(n_t):
                        tt0, tt1 = ti * ct, min((ti + 1) * ct, t_tot)
                        k = (ti, yi, xi)
                        tile_specs[k] = (tt1 - tt0, ty1 - ty0, tx1 - tx0)
                        tile_targets.setdefault(k, []).append(
                            (ci, tt0, tt1, oy0 - y0, oy1 - y0, ox0 - x0, ox1 - x0, oy0 - ty0, oy1 - ty0, ox0 - tx0, ox1 - tx0)
                        )

        items = [(k, tile_specs[k], tile_targets[k]) for k in tile_specs]
        def _done(buf, targets):
            for ci, tt0, tt1, dy0, dy1, dx0, dx1, sy0, sy1, sx0, sx1 in targets:
                cutouts[ci][tt0:tt1, dy0:dy1, dx0:dx1] = buf[:, sy0:sy1, sx0:sx1]

        self._run_sliding_eq(
            items, n_w, inflight, ffi.DAOS_OO_RO, False,
            lambda it: (it[0][0], it[0][1], it[0][2], np.empty(it[1], dtype=dtype), it[2]), _done,
        )
        return cutouts

    @staticmethod
    def read_cutouts_4d(
        bands: list["DAOSRawCube"], shape_3d: tuple[int, int, int],
        coords: list[tuple[int, int]], half: int = 64, dtype=np.float32, workers_per_band: int = 4,
    ) -> list[list[np.ndarray]]:
        if not bands or not coords:
            return [[] for _ in bands]
        with ThreadPoolExecutor(max_workers=len(bands)) as ex:
            futs = [ex.submit(b.read_cutouts, shape_3d, coords, half=half, dtype=dtype, workers=workers_per_band) for b in bands]
            return [f.result() for f in futs]
