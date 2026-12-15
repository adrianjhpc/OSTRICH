#!/usr/bin/env python3
"""Distributed MPI + ducc0.wgridder 4D residual snapshot imager streaming directly to DAOS/Zarr."""
from __future__ import annotations

def _ensure_external_zarr_daos() -> None:
    import os, sys
    from pathlib import Path
    ext = os.environ.get("OSTRICH_ZARR_DAOS_PATH")
    if ext and Path(ext).exists() and ext not in sys.path:
        sys.path.insert(0, ext)


import argparse
from concurrent.futures import ThreadPoolExecutor
import resource
import sys
import time
from pathlib import Path

from astropy.io import fits
import casacore.tables as ct
import ducc0
from mpi4py import MPI
import numpy as np
import zarr
from zarr.storage import LocalStore
try:
    _ensure_external_zarr_daos()
    from zarr_daos import DAOSArrayStore
except ImportError:  # optional external zarr-DAOS backend
    DAOSArrayStore = None

C_LIGHT = 299792458.0


def _collect_rss_gib(comm: MPI.Comm) -> tuple[float, float]:
    my_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2)
    node_comm = comm.Split_type(MPI.COMM_TYPE_SHARED)
    try:
        node_rss = node_comm.allreduce(my_rss, op=MPI.SUM)
    finally:
        node_comm.Free()
    return float(comm.reduce(my_rss, op=MPI.MAX, root=0) or 0.0), float(
        comm.reduce(node_rss, op=MPI.MAX, root=0) or 0.0
    )


def _load_or_build_wcs_header(ms_path: Path, ny: int, nx: int, cell_arcsec: float, wcs_fits: Path | None) -> str:
    if wcs_fits is not None and wcs_fits.exists():
        hdr = fits.getheader(wcs_fits)
        clean = fits.Header()
        for card in hdr.cards:
            if card.keyword in ("CONTINUE", "HISTORY", "COMMENT", ""):
                continue
            try:
                _ = card.image
                clean.append(card)
            except Exception:
                continue
        return clean.tostring(sep="\n")

    with ct.table(str(ms_path / "FIELD"), readonly=True, ack=False) as tf:
        phase_dir = tf.getcol("PHASE_DIR")[0, 0]
    ra_deg = float(np.degrees(phase_dir[0])) % 360.0
    dec_deg = float(np.degrees(phase_dir[1]))
    hdr = fits.Header()
    hdr["NAXIS"] = 2
    hdr["NAXIS1"] = nx
    hdr["NAXIS2"] = ny
    hdr["CTYPE1"] = "RA---SIN"
    hdr["CTYPE2"] = "DEC--SIN"
    hdr["CRPIX1"] = nx // 2 + 1
    hdr["CRPIX2"] = ny // 2 + 1
    hdr["CRVAL1"] = ra_deg
    hdr["CRVAL2"] = dec_deg
    hdr["CDELT1"] = -cell_arcsec / 3600.0
    hdr["CDELT2"] = cell_arcsec / 3600.0
    hdr["CUNIT1"] = "deg"
    hdr["CUNIT2"] = "deg"
    hdr["RADESYS"] = "ICRS"
    return hdr.tostring(sep="\n")


def _inspect_ms(ms_path: Path, n_time: int, n_freq: int, slab_t: int) -> dict:
    with ct.table(str(ms_path / "SPECTRAL_WINDOW"), readonly=True, ack=False) as tspw:
        n_spw = tspw.nrows()
        if n_spw != 1:
            raise ValueError(f"Expected 1 SPW in {ms_path}, found {n_spw} (multi-SPW requires grouping by DATA_DESC_ID)")
        freqs = np.asarray(tspw.getcol("CHAN_FREQ")[0], dtype=np.float64)

    n_chan = len(freqs)
    ch_edges = [int(round(b * n_chan / n_freq)) for b in range(n_freq + 1)]
    band_freqs_mhz = [float(np.mean(freqs[ch_edges[b] : ch_edges[b + 1]]) * 1e-6) for b in range(n_freq)]

    with ct.table(str(ms_path), readonly=True, ack=False) as tbl:
        cols = set(tbl.colnames())
        has_model = "MODEL_DATA" in cols
        has_wspec = "WEIGHT_SPECTRUM" in cols
        times = np.asarray(tbl.getcol("TIME"), dtype=np.float64)

    if len(times) == 0:
        raise ValueError(f"Empty MS: {ms_path}")
    if not np.all(np.diff(times) >= -1e-9):
        raise ValueError("MS TIME column is not monotonically non-decreasing; sort MS by TIME first.")

    # Locate contiguous row spans for each unique timestamp
    change = np.flatnonzero(np.diff(times) > 1e-7) + 1
    ts_starts = np.concatenate(([0], change))
    ts_ends = np.concatenate((change, [len(times)]))
    n_unique_t = len(ts_starts)

    # Map n_unique_t timestamps uniformly into n_time output intervals (matching WSClean -intervals-out)
    interval_row_spans: list[tuple[int, int]] = []
    for t_out in range(n_time):
        u0 = int((t_out * n_unique_t) // n_time)
        u1 = int(((t_out + 1) * n_unique_t) // n_time)
        if u1 <= u0:
            interval_row_spans.append((0, 0))
        else:
            interval_row_spans.append((int(ts_starts[u0]), int(ts_ends[u1 - 1])))

    # Group intervals into chunk-aligned slabs of size slab_t
    slabs = []
    for t0 in range(0, n_time, slab_t):
        t1 = min(t0 + slab_t, n_time)
        spans = interval_row_spans[t0:t1]
        non_empty = [s for s in spans if s[1] > s[0]]
        r0 = non_empty[0][0] if non_empty else 0
        r1 = non_empty[-1][1] if non_empty else 0
        rel_spans = [(s0 - r0, s1 - r0) if s1 > s0 else (0, 0) for s0, s1 in spans]
        slabs.append((t0, t1, r0, r1, rel_spans))

    return {
        "freqs": freqs,
        "ch_edges": ch_edges,
        "band_freqs_mhz": band_freqs_mhz,
        "has_model": has_model,
        "has_wspec": has_wspec,
        "n_rows": len(times),
        "n_unique_t": n_unique_t,
        "slabs": slabs,
    }


def _padded_weight_grid(n: int, padding: float) -> int:
    if padding <= 1.0:
        return n
    return int(np.ceil((n * padding) / 4.0)) * 4


def _briggs_weights(
    uvw: np.ndarray,
    freq: np.ndarray,
    wgt: np.ndarray,
    ny: int,
    nx: int,
    cell_rad: float,
    robust: float,
    weight_padding: float = 1.2,
) -> np.ndarray:
    """Compute WSClean-matched Briggs weights using sparse floor-binned padded UV cells."""
    w_out = np.zeros_like(wgt, dtype=np.float32)
    mask = wgt > 0
    if not np.any(mask):
        return w_out

    ny_pad = _padded_weight_grid(ny, weight_padding)
    nx_pad = _padded_weight_grid(nx, weight_padding)
    ny_half = (ny_pad // 2) + 1

    inv_c = 1.0 / C_LIGHT
    u_lam = uvw[:, 0:1] * (freq[None, :] * inv_c)
    v_lam = uvw[:, 1:2] * (freq[None, :] * inv_c)

    # Match WSClean ImageWeights Hermitian fold (v < 0) and floor binning on padded grid
    neg = v_lam < 0.0
    u_f = np.where(neg, -u_lam, u_lam)
    v_f = np.where(neg, -v_lam, v_lam)

    iu = np.floor(u_f * (nx_pad * cell_rad)).astype(np.int64) + (nx_pad // 2)
    iv = np.floor(v_f * (ny_pad * cell_rad)).astype(np.int64)

    valid = mask & (iu >= 0) & (iu < nx_pad) & (iv >= 0) & (iv < ny_half)
    if not np.any(valid):
        return w_out

    flat_idx = iv[valid] * nx_pad + iu[valid]
    w_val = wgt[valid].astype(np.float64, copy=False)

    _, inv = np.unique(flat_idx, return_inverse=True)
    cell_w = np.bincount(inv, weights=w_val)

    sum_w = float(np.sum(cell_w))
    sum_w2 = float(np.sum(cell_w * cell_w))
    if sum_w <= 0.0 or sum_w2 <= 0.0:
        return w_out

    f2 = ((5.0 * (10.0 ** (-robust))) ** 2) / (sum_w2 / sum_w)
    w_briggs = w_val / (1.0 + cell_w[inv] * f2)
    w_out[valid] = w_briggs.astype(np.float32, copy=False)
    return w_out


def _read_slab_stokes_i(
    ms_path: Path,
    r0: int,
    r1: int,
    has_model: bool,
    has_wspec: bool,
    subtract_model: bool,
    data_col: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read one contiguous slab of MS rows and form Stokes I (DATA - MODEL_DATA) and weights."""
    nrow = r1 - r0
    with ct.table(str(ms_path), readonly=True, ack=False) as tbl:
        uvw = np.asarray(tbl.getcol("UVW", startrow=r0, nrow=nrow), dtype=np.float64)
        data = np.asarray(tbl.getcol(data_col, startrow=r0, nrow=nrow), dtype=np.complex64)
        if subtract_model and has_model:
            model = np.asarray(tbl.getcol("MODEL_DATA", startrow=r0, nrow=nrow), dtype=np.complex64)
            data -= model
            del model
        flags = np.asarray(tbl.getcol("FLAG", startrow=r0, nrow=nrow), dtype=bool)
        flag_row = np.asarray(tbl.getcol("FLAG_ROW", startrow=r0, nrow=nrow), dtype=bool)
        ant1 = np.asarray(tbl.getcol("ANTENNA1", startrow=r0, nrow=nrow), dtype=np.int32)
        ant2 = np.asarray(tbl.getcol("ANTENNA2", startrow=r0, nrow=nrow), dtype=np.int32)
        if has_wspec:
            wgt = np.asarray(tbl.getcol("WEIGHT_SPECTRUM", startrow=r0, nrow=nrow), dtype=np.float32)
        else:
            w2d = np.asarray(tbl.getcol("WEIGHT", startrow=r0, nrow=nrow), dtype=np.float32)
            wgt = np.broadcast_to(w2d[:, None, :], data.shape).copy()

    # Parallel hands are index 0 and -1 (XX/YY or RR/LL; handles 1-, 2-, and 4-pol MS)
    npol = data.shape[2]
    row_ok = (~flag_row) & (ant1 != ant2)
    if npol == 1:
        vis_i = data[:, :, 0]
        w_i = np.where(row_ok[:, None] & (~flags[:, :, 0]), wgt[:, :, 0], 0.0).astype(np.float32)
    else:
        p0, p1 = 0, npol - 1
        good = row_ok[:, None] & (~flags[:, :, p0]) & (~flags[:, :, p1])
        w0 = np.where(good, np.maximum(wgt[:, :, p0], 0.0), 0.0)
        w1 = np.where(good, np.maximum(wgt[:, :, p1], 0.0), 0.0)
        w_sum = w0 + w1
        vis_i = np.zeros(data.shape[:2], dtype=np.complex64)
        nz = w_sum > 0.0
        vis_i[nz] = (w0[nz] * data[:, :, p0][nz] + w1[nz] * data[:, :, p1][nz]) / w_sum[nz]
        w_i = w_sum.astype(np.float32, copy=False)

    # Guard against NaNs/Infs in visibilities or weights
    finite = np.isfinite(vis_i.real) & np.isfinite(vis_i.imag) & np.isfinite(w_i) & (w_i > 0.0)
    vis_i = np.where(finite, vis_i, 0.0j).astype(np.complex64, copy=False)
    w_i = np.where(finite, w_i, 0.0).astype(np.float32, copy=False)
    return uvw, vis_i, w_i


def _grid_one_frame(
    uvw: np.ndarray,
    freq: np.ndarray,
    vis: np.ndarray,
    wgt: np.ndarray,
    ny: int,
    nx: int,
    cell_rad: float,
    robust: float | None,
    epsilon: float,
    nthreads: int,
    flip_u: bool,
    flip_v: bool,
    flip_w: bool,
    transpose_out: bool,
    conjugate_vis: bool,
    weight_padding: float = 1.2,
) -> np.ndarray:
    if len(uvw) == 0 or not np.any(wgt > 0):
        return np.zeros((ny, nx), dtype=np.float32)

    if robust is not None:
        w_use = _briggs_weights(uvw, freq, wgt, ny, nx, cell_rad, robust, weight_padding=weight_padding)
    else:
        w_use = wgt

    w_tot = float(np.sum(w_use, dtype=np.float64))
    if w_tot <= 0.0:
        return np.zeros((ny, nx), dtype=np.float32)

    vis_use = np.ascontiguousarray(vis.conj() if conjugate_vis else vis, dtype=np.complex64)
    w_use = np.ascontiguousarray(w_use, dtype=np.float32)
    uvw_c = np.ascontiguousarray(uvw, dtype=np.float64)
    freq_c = np.ascontiguousarray(freq, dtype=np.float64)

    dirty = ducc0.wgridder.vis2dirty(
        uvw=uvw_c,
        freq=freq_c,
        vis=vis_use,
        wgt=w_use,
        npix_x=nx,
        npix_y=ny,
        pixsize_x=cell_rad,
        pixsize_y=cell_rad,
        epsilon=epsilon,
        do_wgridding=True,
        flip_u=flip_u,
        flip_v=flip_v,
        flip_w=flip_w,
        divide_by_n=True,
        nthreads=nthreads,
        verbosity=0,
    )
    img = (dirty / w_tot).astype(np.float32, copy=False)
    if transpose_out:
        img = np.ascontiguousarray(img.T)
    return img


def _verify_against_reference(
    args: argparse.Namespace,
    meta: dict,
    cell_rad: float,
) -> None:
    """Grid a single (t, band) frame and verify orientation + correlation against existing WSClean cube."""
    t_idx = args.verify_t
    fi = args.verify_band
    slab_idx = t_idx // args.slab_t
    t0, _, r0, r1, rel_spans = meta["slabs"][slab_idx]
    s0, s1 = rel_spans[t_idx - t0]
    ch0, ch1 = meta["ch_edges"][fi], meta["ch_edges"][fi + 1]

    print(f"[VERIFY] Reading MS rows {r0 + s0}:{r0 + s1} for t={t_idx}, band={fi} (ch {ch0}:{ch1})")
    uvw, vis_i, w_i = _read_slab_stokes_i(
        args.ms, r0 + s0, r0 + s1, meta["has_model"], meta["has_wspec"], not args.no_subtract_model, args.data_col
    )
    freq_b = meta["freqs"][ch0:ch1]
    vis_b = vis_i[:, ch0:ch1]
    w_b = w_i[:, ch0:ch1]

    if args.verify_daos_cont:
        ref_store = DAOSArrayStore(pool=args.pool, cont=args.verify_daos_cont, prefix=args.prefix, read_only=True)
        try:
            ref_arr = zarr.open_array(store=ref_store, path="residual_4d", mode="r")
            ref_img = np.asarray(ref_arr[t_idx, fi, :, :], dtype=np.float32)
        finally:
            ref_store.close()
    elif args.verify_fits:
        with fits.open(args.verify_fits, memmap=False) as hdul:
            ref_img = np.squeeze(hdul[0].data).astype(np.float32)
    else:
        raise ValueError("Provide --verify-daos-cont or --verify-fits")

    ref_rms = float(np.sqrt(np.mean(ref_img.astype(np.float64) ** 2)))
    print(f"[VERIFY] Reference image shape={ref_img.shape} rms={ref_rms*1e3:.4f} mJy/b max={np.max(np.abs(ref_img))*1e3:.4f} mJy/b")

    # Test orientation/sign flags on one gridded frame + conjugate
    best = (-2.0, None)
    for conj in (False, True):
        for flip_w in (False, True):
            t_g = time.perf_counter()
            raw = _grid_one_frame(
                uvw, freq_b, vis_b, w_b, args.ny, args.nx, cell_rad,
                None if args.natural else args.briggs, args.epsilon, args.grid_threads,
                flip_u=False, flip_v=False, flip_w=flip_w, transpose_out=False, conjugate_vis=conj,
            )
            dt = time.perf_counter() - t_g
            rms = float(np.sqrt(np.mean(raw.astype(np.float64) ** 2)))
            for tr in (False, True):
                cand_base = raw.T if tr else raw
                for fx in (False, True):
                    for fy in (False, True):
                        c = cand_base[::-1 if fy else 1, ::-1 if fx else 1]
                        # Center crop (avoid minor edge padding differences)
                        sl = slice(256, -256)
                        a = c[sl, sl].ravel().astype(np.float64)
                        b = ref_img[sl, sl].ravel().astype(np.float64)
                        corr = float(np.corrcoef(a, b)[0, 1]) if rms > 0 else 0.0
                        if corr > best[0]:
                            best = (corr, (conj, flip_w, tr, fx, fy, rms, dt))

    corr, info = best
    assert info is not None
    conj, flip_w, tr, fx, fy, rms, dt = info
    print(
        f"[VERIFY] BEST match: corr={corr:.5f} | rms_ratio={rms/ref_rms:.4f} | grid_time={dt:.3f}s | "
        f"conj={conj} flip_w={flip_w} transpose={tr} flip_x(flip_u)={fx} flip_y(flip_v)={fy}"
    )


def main() -> None:
    sys.stdout.reconfigure(line_buffering=True)
    p = argparse.ArgumentParser()
    p.add_argument("--ms", type=Path, required=True, help="Path to Measurement Set (with MODEL_DATA populated)")
    p.add_argument("--backend", choices=["zarr-daos", "zarr-lustre", "raw-daos"], default="zarr-daos")
    p.add_argument("--pool", type=str, default="tutorial")
    p.add_argument("--cont", type=str, default=None, help="Destination DAOS container (for zarr-daos)")
    p.add_argument("--prefix", type=str, default="vaster_4d")
    p.add_argument("--zarr-path", type=Path, default=None, help="Destination Zarr path (for zarr-lustre)")
    p.add_argument("--wcs-fits", type=Path, default=None, help="Optional deep_model-MFS-image.fits for exact WCS header")
    p.add_argument("--data-col", type=str, default="DATA")
    p.add_argument("--no-subtract-model", action="store_true")
    p.add_argument("--n-time", type=int, default=1800)
    p.add_argument("--n-freq", type=int, default=8)
    p.add_argument("--ny", type=int, default=3584)
    p.add_argument("--nx", type=int, default=3584)
    p.add_argument("--cell-arcsec", type=float, default=2.0)
    p.add_argument("--slab-t", type=int, default=40, help="Time chunk size / slab size (must match search chunks)")
    p.add_argument("--spatial-chunk", type=int, default=256)
    p.add_argument("--briggs", type=float, default=0.0)
    p.add_argument("--weight-padding", type=float, default=1.2, help="UV weighting grid padding factor matching WSClean")
    p.add_argument("--frame-workers", type=int, default=1, help="Concurrent frame workers per band when band_workers=1")
    p.add_argument("--natural", action="store_true", help="Use natural weighting instead of Briggs")
    p.add_argument("--epsilon", type=float, default=1e-4, help="ducc0 wgridder accuracy (1e-4 = fast float32)")
    p.add_argument("--band-workers", type=int, default=4, help="Concurrent sub-bands per rank")
    p.add_argument("--grid-threads", type=int, default=6, help="ducc0 C++ threads per sub-band")
    p.add_argument("--no-compress", action="store_true", help="Disable Zarr compression for uncompressed float32 chunks")
    # Orientation flags (confirm once with --verify-daos-cont)
    p.add_argument("--flip-u", action="store_true", default=False)
    p.add_argument("--no-flip-u", dest="flip_u", action="store_false")
    p.add_argument("--flip-v", action="store_true", default=True)
    p.add_argument("--no-flip-v", dest="flip_v", action="store_false")
    p.add_argument("--flip-w", action="store_true", default=False)
    p.add_argument("--conjugate-vis", action="store_true", default=False)
    p.add_argument("--no-transpose", dest="transpose_out", action="store_false", default=True)
    # Single-frame verification mode
    p.add_argument("--verify-daos-cont", type=str, default=None, help="Verify 1 frame against existing DAOS Zarr container")
    p.add_argument("--verify-fits", type=Path, default=None, help="Verify 1 frame against a single WSClean FITS file")
    p.add_argument("--verify-t", type=int, default=500)
    p.add_argument("--verify-band", type=int, default=0)
    args = p.parse_args()

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    cell_rad = np.deg2rad(args.cell_arcsec / 3600.0)

    t_all0 = time.perf_counter()
    if rank == 0:
        meta = _inspect_ms(args.ms, args.n_time, args.n_freq, args.slab_t)
        wcs_str = _load_or_build_wcs_header(args.ms, args.ny, args.nx, args.cell_arcsec, args.wcs_fits)
    else:
        meta = None
        wcs_str = None

    if args.verify_daos_cont or args.verify_fits:
        if rank == 0:
            assert meta is not None
            _verify_against_reference(args, meta, cell_rad)
        comm.Barrier()
        return

    meta = comm.bcast(meta, root=0)
    assert meta is not None

    store = None
    arr = None
    raw_bands = None
    if args.backend == "zarr-daos":
        if not args.cont:
            raise ValueError("--cont is required for --backend zarr-daos")
        store = DAOSArrayStore(pool=args.pool, cont=args.cont, prefix=args.prefix, read_only=False)
    elif args.backend == "raw-daos":
        if not args.cont:
            raise ValueError("--cont is required for --backend raw-daos")
        from ostrich.storage.daos_raw_backend import DAOSRawCube
        raw_bands = [
            DAOSRawCube(
                pool=args.pool,
                cont=args.cont,
                prefix=f"{args.prefix}_b{fi}",
                read_only=False,
                tile_shape=(args.slab_t, args.spatial_chunk, args.spatial_chunk),
            )
            for fi in range(args.n_freq)
        ]
    else:
        if args.zarr_path is None:
            raise ValueError("--zarr-path is required for --backend zarr-lustre")
        store = LocalStore(str(args.zarr_path))

    try:
        # Rank 0 creates Zarr metadata (for Zarr backends) and logs run parameters
        if rank == 0:
            if raw_bands is None:
                create_kwargs = dict(
                    store=store,
                    path="residual_4d",
                    mode="w",
                    shape=(args.n_time, args.n_freq, args.ny, args.nx),
                    chunks=(args.slab_t, 1, args.spatial_chunk, args.spatial_chunk),
                    dtype="float32",
                )
                if int(zarr.__version__.split(".")[0]) >= 3:
                    v3_kw = {k: v for k, v in create_kwargs.items() if k not in ("path", "mode", "compressor", "compressors")}
                    v3_kw["name"] = create_kwargs.get("path", "residual_4d")
                    v3_kw["overwrite"] = True
                    if args.no_compress:
                        v3_kw["compressors"] = []
                    arr0 = zarr.create_array(**v3_kw)
                else:
                    if args.no_compress:
                        create_kwargs["compressor"] = None
                    arr0 = zarr.open_array(**create_kwargs)
                arr0.attrs["wcs_header"] = wcs_str
                arr0.attrs["band_freqs_mhz"] = meta["band_freqs_mhz"]
            compress_flag = False if raw_bands is not None else (not args.no_compress)
            print(
                f"[INIT  ] backend={args.backend} ranks={size} band_workers={args.band_workers} frame_workers={args.frame_workers} "
                f"grid_threads={args.grid_threads} | ms_rows={meta['n_rows']} unique_t={meta['n_unique_t']} "
                f"slabs={len(meta['slabs'])} shape={(args.n_time, args.n_freq, args.ny, args.nx)} "
                f"chunks={(args.slab_t, 1, args.spatial_chunk, args.spatial_chunk)} "
                f"weight={'natural' if args.natural else f'briggs({args.briggs})'} compress={compress_flag}",
                flush=True,
            )
        comm.Barrier()

        if raw_bands is None:
            arr = zarr.open_array(store=store, path="residual_4d", mode="r+")
        my_slabs = list(enumerate(meta["slabs"]))[rank::size]

        t_ms_local = 0.0
        t_grid_local = 0.0
        t_write_local = 0.0
        retries_local = 0
        robust = None if args.natural else args.briggs

        for slab_idx, (t0, t1, r0, r1, rel_spans) in my_slabs:
            nt_slab = t1 - t0
            tm0 = time.perf_counter()
            if r1 > r0:
                uvw, vis_i, w_i = _read_slab_stokes_i(
                    args.ms, r0, r1, meta["has_model"], meta["has_wspec"], not args.no_subtract_model, args.data_col
                )
            else:
                uvw = np.empty((0, 3), dtype=np.float64)
                vis_i = np.empty((0, len(meta["freqs"])), dtype=np.complex64)
                w_i = np.empty((0, len(meta["freqs"])), dtype=np.float32)
            t_ms_local += time.perf_counter() - tm0

            def _grid_band(fi: int, frame_ex: ThreadPoolExecutor | None) -> tuple[np.ndarray, float]:
                ch0, ch1 = meta["ch_edges"][fi], meta["ch_edges"][fi + 1]
                freq_b = meta["freqs"][ch0:ch1]
                band_cube = np.zeros((nt_slab, args.ny, args.nx), dtype=np.float32)

                tg0 = time.perf_counter()

                def _one_t(item: tuple[int, tuple[int, int]]) -> None:
                    lt, (s0, s1) = item
                    if s1 <= s0:
                        return
                    band_cube[lt] = _grid_one_frame(
                        uvw[s0:s1],
                        freq_b,
                        vis_i[s0:s1, ch0:ch1],
                        w_i[s0:s1, ch0:ch1],
                        args.ny,
                        args.nx,
                        cell_rad,
                        robust,
                        args.epsilon,
                        args.grid_threads,
                        args.flip_u,
                        args.flip_v,
                        args.flip_w,
                        args.transpose_out,
                        args.conjugate_vis,
                        args.weight_padding,
                    )

                items = list(enumerate(rel_spans))
                if frame_ex is not None:
                    list(frame_ex.map(_one_t, items))
                else:
                    for item in items:
                        _one_t(item)
                return band_cube, time.perf_counter() - tg0

            def _write_band(fi: int, band_cube: np.ndarray) -> tuple[float, int]:
                tw0 = time.perf_counter()
                b_retries = 0
                for attempt in range(3):
                    try:
                        if raw_bands is not None:
                            raw_bands[fi].write_slab(band_cube, t_offset=t0)
                        else:
                            arr[t0:t1, fi, :, :] = band_cube
                        break
                    except Exception as exc:
                        if attempt == 2:
                            raise
                        b_retries += 1
                        print(f"[RETRY ] rank={rank} slab={slab_idx} band={fi} attempt={attempt+1} err={exc}", flush=True)
                        time.sleep(0.25 * (attempt + 1))
                return time.perf_counter() - tw0, b_retries

            if args.band_workers <= 1:
                res = []
                frame_ex = ThreadPoolExecutor(max_workers=args.frame_workers) if args.frame_workers > 1 else None
                write_ex = ThreadPoolExecutor(max_workers=1)
                pending_write = None
                try:
                    for fi in range(args.n_freq):
                        band_cube, t_g = _grid_band(fi, frame_ex)
                        if pending_write is not None:
                            t_w_prev, br_prev = pending_write.result()
                            res.append((0.0, t_w_prev, br_prev))
                        pending_write = write_ex.submit(_write_band, fi, band_cube)
                        res.append((t_g, 0.0, 0))
                    if pending_write is not None:
                        t_w_prev, br_prev = pending_write.result()
                        res.append((0.0, t_w_prev, br_prev))
                finally:
                    write_ex.shutdown(wait=True)
                    if frame_ex is not None:
                        frame_ex.shutdown(wait=True)
            else:
                def _do_band(fi: int) -> tuple[float, float, int]:
                    band_cube, t_g = _grid_band(fi, None)
                    t_w, b_retries = _write_band(fi, band_cube)
                    return t_g, t_w, b_retries

                with ThreadPoolExecutor(max_workers=args.band_workers) as ex:
                    res = list(ex.map(_do_band, range(args.n_freq)))

            for tg, tw, br in res:
                t_grid_local += tg
                t_write_local += tw
                retries_local += br

            del uvw, vis_i, w_i
            print(
                f"[SLAB  ] rank={rank:2d} slab={slab_idx:2d}/{len(meta['slabs'])} t={t0:4d}:{t1:4d} done",
                flush=True,
            )

        comm.Barrier()
        t_wall = time.perf_counter() - t_all0

        t_ms_sum = float(comm.reduce(t_ms_local, op=MPI.SUM, root=0) or 0.0)
        t_grid_sum = float(comm.reduce(t_grid_local, op=MPI.SUM, root=0) or 0.0)
        t_write_sum = float(comm.reduce(t_write_local, op=MPI.SUM, root=0) or 0.0)
        retries_tot = int(comm.reduce(retries_local, op=MPI.SUM, root=0) or 0)
        max_rank_rss, max_node_rss = _collect_rss_gib(comm)

        if rank == 0:
            total_gib = (args.n_time * args.n_freq * args.ny * args.nx * 4) / (1024**3)
            print(
                f"[SUMMARY] stage=ducc0-image backend={args.backend} (ranks={size}, bw={args.band_workers}, fw={args.frame_workers}, gt={args.grid_threads}) | "
                f"wall={t_wall:.3f}s ({total_gib:.2f} GiB, {total_gib/t_wall:.2f} GiB/s eff) | "
                f"ms_sum={t_ms_sum:.1f}s grid_sum={t_grid_sum:.1f}s write_sum={t_write_sum:.1f}s | "
                f"retries={retries_tot} | max_rss={max_rank_rss:.1f} GiB/rank ({max_node_rss:.1f} GiB/node)",
                flush=True,
            )
    finally:
        if raw_bands is not None:
            for rb in raw_bands:
                rb.close()
        if store is not None and args.backend == "zarr-daos":
            store.close()


if __name__ == "__main__":
    main()
