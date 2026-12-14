#!/usr/bin/env python3
"""Multi-node MPI + threaded 4D VASTER Filter search (zarr-daos, zarr-lustre, raw-daos)."""
from __future__ import annotations

def _ensure_external_zarr_daos() -> None:
    import os, sys
    from pathlib import Path
    ext = os.environ.get("OSTRICH_ZARR_DAOS_PATH")
    if ext and Path(ext).exists() and ext not in sys.path:
        sys.path.insert(0, ext)


import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import resource
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpi4py import MPI
import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.ndimage import binary_dilation
import zarr
from zarr.storage import LocalStore
from astropy.io import fits
from astropy.wcs import WCS
try:
    _ensure_external_zarr_daos()
    from zarr_daos import DAOSArrayStore
except ImportError:  # optional external zarr-DAOS backend
    DAOSArrayStore = None

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from ostrich.storage.daos_raw_backend import DAOSRawCube  # noqa: E402

VASTER_SRC = "/lustre/home/nx01/nx01/adrianj/vast-fastdetection/src"
if VASTER_SRC not in sys.path:
    sys.path.insert(0, VASTER_SRC)
from vaster.vastfast.cube import Filter  # noqa: E402


def _collect_rss_gib(comm: MPI.Comm) -> tuple[float, float]:
    """Return (max_rank_rss_gib, max_node_rss_gib) on rank 0."""
    my_rss_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2)
    node_comm = comm.Split_type(MPI.COMM_TYPE_SHARED)
    try:
        node_rss_gib = node_comm.allreduce(my_rss_gib, op=MPI.SUM)
    finally:
        node_comm.Free()
    max_rank_rss = comm.reduce(my_rss_gib, op=MPI.MAX, root=0)
    max_node_rss = comm.reduce(node_rss_gib, op=MPI.MAX, root=0)
    return float(max_rank_rss or 0.0), float(max_node_rss or 0.0)


def _load_celestial_wcs(arr, wcs_fits=None):
    hdr = None
    if arr is not None and "wcs_header" in arr.attrs:
        raw = arr.attrs["wcs_header"]
        try:
            hdr = fits.Header.fromstring(raw, sep="\n" if "\n" in raw else "")
        except Exception:
            hdr = None
    if hdr is None and wcs_fits is not None:
        hdr = fits.getheader(wcs_fits)
    if hdr is None:
        return None

    clean_hdr = fits.Header()
    for card in hdr.cards:
        if card.keyword in ("CONTINUE", "HISTORY", "COMMENT", ""):
            continue
        try:
            _ = card.image
            clean_hdr.append(card)
        except Exception:
            continue
    return WCS(clean_hdr).celestial


def _build_continuum_mask(fits_path: Path, thresh_mjy: float, radius: int) -> np.ndarray:
    with fits.open(fits_path, memmap=False) as hdul:
        img = np.squeeze(hdul[0].data).astype(np.float32, copy=False)
    mask = (np.abs(img) * 1e3) >= thresh_mjy
    if radius > 0 and np.any(mask):
        yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
        struct = (yy * yy + xx * xx) <= radius * radius
        mask = binary_dilation(mask, structure=struct)
    return mask


def _select_valid_time_mask(cube: np.ndarray, rfi_sigma: float, chunk_t: int = 32) -> np.ndarray:
    nt = cube.shape[0]
    valid = np.zeros(nt, dtype=bool)
    rms_all = np.zeros(nt, dtype=np.float64)
    n_pix = float(cube.shape[1] * cube.shape[2])
    for t0 in range(0, nt, chunk_t):
        blk = cube[t0 : t0 + chunk_t]
        t1 = t0 + blk.shape[0]
        ss = np.einsum("ijk,ijk->i", blk, blk, dtype=np.float64)
        if np.isnan(ss).any():
            nz = np.any(blk != 0, axis=(1, 2))
            valid[t0:t1] = nz
            if rfi_sigma > 0 and np.any(nz):
                rms_all[t0:t1][nz] = np.sqrt(np.mean(blk[nz].astype(np.float64) ** 2, axis=(1, 2)))
        else:
            nz = ss > 0.0
            valid[t0:t1] = nz
            if rfi_sigma > 0 and np.any(nz):
                rms_all[t0:t1][nz] = np.sqrt(ss[nz] / n_pix)
    if rfi_sigma <= 0 or int(np.sum(valid)) < 4:
        return valid
    rms = rms_all[valid]
    med = float(np.median(rms))
    mad = 1.4826 * float(np.median(np.abs(rms - med)))
    if mad > 0:
        good_rms = rms <= (med + rfi_sigma * mad)
        idx = np.flatnonzero(valid)
        valid = np.zeros_like(valid)
        valid[idx[good_rms]] = True
    return valid


def _fast_chisquare_gemm(
    tile: np.ndarray, valid_t: np.ndarray, window_size: int = 299, step: int = 69, chunk_t: int = 4
) -> np.ndarray:
    """Streaming, L3-resident equivalent of vaster.vastfast.cube.Filter.fmap('chisquare')."""
    valid_idx = np.flatnonzero(valid_t)
    n_valid = len(valid_idx)
    ny, nx = tile.shape[1], tile.shape[2]
    ridx = int(window_size / 2)
    xp_y = np.arange(ridx + 1, ny - ridx, step=step)
    xp_x = np.arange(ridx + 1, nx - ridx, step=step)
    ky, kx = len(xp_y), len(xp_x)
    if ky < 2 or kx < 2:
        flt = Filter(tile[valid_t])
        flt.fmap("chisquare")
        return np.nan_to_num(flt.map, nan=0.0, posinf=0.0, neginf=0.0)

    ynew, xnew = np.arange(ny), np.arange(nx)
    W_y = np.empty((ny, ky), dtype=np.float32)
    W_x = np.empty((nx, kx), dtype=np.float32)
    for j in range(ky):
        Z = np.zeros((ky, kx), dtype=np.float64)
        Z[j, :] = 1.0
        W_y[:, j] = RectBivariateSpline(xp_y, xp_x, Z, kx=1, ky=1)(ynew, xnew)[:, 0].astype(np.float32)
    for j in range(kx):
        Z = np.zeros((ky, kx), dtype=np.float64)
        Z[:, j] = 1.0
        W_x[:, j] = RectBivariateSpline(xp_y, xp_x, Z, kx=1, ky=1)(ynew, xnew)[0, :].astype(np.float32)

    b0_y, b0_x = xp_y - ridx, xp_x - ridx
    B_y = np.zeros((ky, ny), dtype=np.float32)
    B_x = np.zeros((kx, nx), dtype=np.float32)
    for i, b0 in enumerate(b0_y):
        B_y[i, b0 : b0 + window_size] = 1.0
    for j, b0 in enumerate(b0_x):
        B_x[j, b0 : b0 + window_size] = 1.0
    B_xT = np.ascontiguousarray(B_x.T)
    W_xT = np.ascontiguousarray(W_x.T)
    inv_n = np.float32(1.0 / (window_size * window_size))

    buf = np.empty((chunk_t, ny, nx), dtype=np.float32)
    buf2 = np.empty((chunk_t, ny, nx), dtype=np.float32)

    mean_acc = np.zeros((ny, nx), dtype=np.float64)
    cnt_acc = np.zeros((ny, nx), dtype=np.int32)
    has_any_nan = False
    for c0 in range(0, n_valid, chunk_t):
        idx = valid_idx[c0 : c0 + chunk_t]
        tc = len(idx)
        b = buf[:tc]
        np.take(tile, idx, axis=0, out=b)
        if np.isnan(b).any():
            has_any_nan = True
            m = ~np.isnan(b)
            mean_acc += np.where(m, b, 0.0).sum(axis=0, dtype=np.float64)
            cnt_acc += m.sum(axis=0, dtype=np.int32)
        else:
            mean_acc += b.sum(axis=0, dtype=np.float64)
            cnt_acc += tc
    mean = (mean_acc / np.maximum(cnt_acc, 1)).astype(np.float32)

    chi2_acc = np.zeros((ny, nx), dtype=np.float64)
    for c0 in range(0, n_valid, chunk_t):
        idx = valid_idx[c0 : c0 + chunk_t]
        tc = len(idx)
        b = buf[:tc]
        b2 = buf2[:tc]
        np.take(tile, idx, axis=0, out=b)

        if has_any_nan and np.isnan(b).any():
            rms_i = np.empty((tc, ky, kx), dtype=np.float32)
            for iy, y0 in enumerate(b0_y):
                for ix, x0 in enumerate(b0_x):
                    rms_i[:, iy, ix] = np.nanstd(b[:, y0 : y0 + window_size, x0 : x0 + window_size], axis=(1, 2))
        else:
            c_frame = b.mean(axis=(1, 2), keepdims=True)
            np.subtract(b, c_frame, out=b2)
            s1 = np.matmul(np.matmul(B_y, b2), B_xT)
            np.multiply(b2, b2, out=b2)
            s2 = np.matmul(np.matmul(B_y, b2), B_xT)
            mu = s1 * inv_n
            rms_i = np.sqrt(np.maximum(s2 * inv_n - mu * mu, np.float32(0.0)))

        tmp = np.matmul(rms_i, W_xT)
        np.matmul(W_y, tmp, out=b2)
        np.subtract(b, mean, out=b)
        np.divide(b, b2, out=b)
        np.multiply(b, b, out=b)
        chi2_acc += b.sum(axis=0, dtype=np.float64)

    return np.nan_to_num((chi2_acc / (n_valid - 1)).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def _save_candidate_plot(
    out_path: Path,
    rank_idx: int,
    fi: int,
    bands_hit: int,
    cy: int,
    cx: int,
    coord_str: str,
    score: float,
    peak_t: int,
    peak_flux_jy: float,
    cut: np.ndarray,
    good_t_mask: np.ndarray,
    half: int,
    band_labels: list[str],
) -> None:
    n_time, n_freq = cut.shape[0], cut.shape[1]
    dyn_mjy = cut[:, :, half, half] * 1e3
    stamp_mjy = cut[peak_t, fi] * 1e3
    dyn_masked = np.where(good_t_mask.T, dyn_mjy, np.nan)

    fig = plt.figure(figsize=(12, 8), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1.0])

    ax_img = fig.add_subplot(gs[0, 0])
    vmax = float(np.nanpercentile(np.abs(stamp_mjy), 99.5)) or 1.0
    im = ax_img.imshow(stamp_mjy, origin="lower", cmap="inferno", vmin=-vmax, vmax=vmax)
    ax_img.axhline(half, color="cyan", lw=0.7, alpha=0.7)
    ax_img.axvline(half, color="cyan", lw=0.7, alpha=0.7)
    ax_img.set_title(f"Spatial Cutout (Band {fi}, t={peak_t})")
    ax_img.set_xlabel("X offset (px)")
    ax_img.set_ylabel("Y offset (px)")
    fig.colorbar(im, ax=ax_img, label="Flux (mJy/beam)", fraction=0.046, pad=0.04)

    ax_dyn = fig.add_subplot(gs[0, 1])
    dvmax = float(np.nanpercentile(np.abs(dyn_masked), 99.5)) or 1.0
    im_d = ax_dyn.imshow(
        dyn_masked.T,
        origin="lower",
        aspect="auto",
        cmap="RdBu_r",
        vmin=-dvmax,
        vmax=dvmax,
        interpolation="nearest",
    )
    ax_dyn.axvline(peak_t, color="black", ls="--", lw=1.0, alpha=0.8)
    ax_dyn.set_yticks(range(n_freq))
    ax_dyn.set_yticklabels(band_labels)
    ax_dyn.set_title("Dynamic Spectrum (Center Pixel)")
    ax_dyn.set_xlabel("Time index")
    ax_dyn.set_ylabel("Sub-band")
    fig.colorbar(im_d, ax=ax_dyn, label="Flux (mJy/beam)", fraction=0.046, pad=0.04)

    ax_lc = fig.add_subplot(gs[1, :])
    t_axis = np.arange(n_time)
    for b in range(n_freq):
        lw = 1.8 if b == fi else 0.9
        alpha = 1.0 if b == fi else 0.65
        ax_lc.plot(t_axis, dyn_masked[:, b], label=f"{band_labels[b]}" + (" *" if b == fi else ""), lw=lw, alpha=alpha)
    ax_lc.axvline(peak_t, color="black", ls="--", lw=1.0, alpha=0.8, label=f"Peak t={peak_t}")
    ax_lc.axhline(0.0, color="gray", lw=0.6, alpha=0.6)
    ax_lc.set_title("Sub-Band Light Curves (* = triggering band)")
    ax_lc.set_xlabel("Time index")
    ax_lc.set_ylabel("Flux (mJy/beam)")
    ax_lc.legend(loc="upper right", ncol=min(n_freq + 1, 5), fontsize=9)
    ax_lc.grid(True, alpha=0.25)

    fig.suptitle(
        f"Candidate #{rank_idx} | {coord_str} | (Y={cy}, X={cx}) | "
        f"Band {fi} ({bands_hit}/{n_freq}) | Chi2={score:.2f} | Peak={peak_flux_jy * 1e3:.2f} mJy/b",
        fontsize=11,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def search_subbands_mpi(
    backend: str,
    store=None,
    raw_bands: list[DAOSRawCube] | None = None,
    raw_shape: tuple[int, int, int, int] | None = None,
    n_cands: int = 15,
    half: int = 64,
    edge_pad: int = 128,
    max_radius_px: int = 0,
    tile_size: int = 512,
    workers: int = 8,
    cutout_workers: int = 8,
    rfi_sigma: float = 5.0,
    continuum_fits: Path | None = None,
    mask_thresh_mjy: float = 10.0,
    mask_radius: int = 24,
    wcs_fits: Path | None = None,
    plot_dir: Path | None = None,
    io_only: bool = False,
    cutouts_only: bool = False,
    coords_csv: Path | None = None,
) -> None:
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    backend_label = {
        "zarr-daos": "DAOS-MPI",
        "zarr-lustre": "ZARR-LUSTRE-MPI",
        "raw-daos": "RAW-DAOS-MPI",
    }[backend]
    mode_label = "cutouts-only" if cutouts_only else ("io-only" if io_only else "full")

    comm.Barrier()
    t_open0 = time.perf_counter()
    if backend == "raw-daos":
        arr = None
        assert raw_bands is not None and raw_shape is not None
        n_time, n_freq, ny, nx = raw_shape
        chunks_desc = (40, 1, 256, 256)
    else:
        arr = zarr.open_array(store=store, path="residual_4d", mode="r")
        n_time, n_freq, ny, nx = arr.shape
        chunks_desc = arr.chunks
    comm.Barrier()
    t_open = time.perf_counter() - t_open0

    def _fetch_cutouts(coords: list[tuple[int, int]]) -> tuple[list[np.ndarray], float, int]:
        cut_retries = 0
        tc0 = time.perf_counter()
        if backend == "raw-daos":
            assert raw_bands is not None
            per_band = [
                raw_bands[fi].read_cutouts((n_time, ny, nx), coords, half=half, workers=cutout_workers)
                for fi in range(n_freq)
            ]
            fetched = [np.stack([per_band[fi][i] for fi in range(n_freq)], axis=1) for i in range(len(coords))]
        else:
            fetched = []
            for idx, (cy, cx) in enumerate(coords):
                for _attempt in range(3):
                    try:
                        fetched.append(arr[:, :, cy - half : cy + half, cx - half : cx + half])
                        break
                    except Exception as _exc:
                        if _attempt == 2:
                            raise
                        cut_retries += 1
                        print(f"[RETRY ] cutout={idx} cy={cy} cx={cx} attempt={_attempt+1} err={_exc}", flush=True)
                        time.sleep(0.25 * (_attempt + 1))
        return fetched, time.perf_counter() - tc0, cut_retries

    # Standalone cold-cache 4D cutout benchmark mode
    if cutouts_only:
        assert coords_csv is not None
        cuts: list[np.ndarray] = []
        t_cuts = 0.0
        cut_retries = 0
        if rank == 0:
            coords: list[tuple[int, int]] = []
            with coords_csv.open("r", newline="") as f:
                for row in csv.DictReader(f):
                    coords.append((int(row["y"]), int(row["x"])))
                    if len(coords) >= n_cands:
                        break
            print(
                f"[OPEN  ] mode=cutouts-only backend={backend_label} | ranks={size} cutout_workers={cutout_workers} | "
                f"shape={(n_time, n_freq, ny, nx)} chunks={chunks_desc} | coords={len(coords)} ({coords_csv.name}) | "
                f"open={t_open:.3f}s"
            )
            if coords:
                cuts, t_cuts, cut_retries = _fetch_cutouts(coords)

        comm.Barrier()
        max_rank_rss, max_node_rss = _collect_rss_gib(comm)
        if rank == 0:
            if not cuts:
                print("[CUTS4D] No coordinates loaded.")
                return
            cuts_gib = (len(cuts) * cuts[0].nbytes) / (1024**3)
            t_total = t_open + t_cuts
            print(
                f"[CUTS4D] count={len(cuts)} shape={cuts[0].shape} | "
                f"vol={cuts_gib:.2f} GiB | wall={t_cuts:.3f}s ({cuts_gib/t_cuts:.2f} GiB/s)"
            )
            print(
                f"[SUMMARY] mode=cutouts-only backend={backend_label} (ranks={size}, cutout_workers={cutout_workers}) | "
                f"open={t_open:.3f}s | cuts={t_cuts:.3f}s ({cuts_gib:.2f} GiB, {cuts_gib/t_cuts:.2f} GiB/s) | "
                f"total={t_total:.3f}s | retries={cut_retries} | "
                f"max_rss={max_rank_rss:.1f} GiB/rank ({max_node_rss:.1f} GiB/node)"
            )
        return

    cel_wcs = _load_celestial_wcs(arr, wcs_fits or continuum_fits) if (rank == 0 and not io_only) else None

    pb_mask = None
    if rank == 0 and not io_only and max_radius_px > 0:
        yy, xx = np.ogrid[:ny, :nx]
        pb_mask = ((yy - (ny - 1) / 2.0) ** 2 + (xx - (nx - 1) / 2.0) ** 2) > (float(max_radius_px) ** 2)
    cont_mask = None
    masked_pct = 0.0
    if rank == 0 and not io_only and continuum_fits is not None:
        cont_mask = _build_continuum_mask(continuum_fits, mask_thresh_mjy, mask_radius)
        if cont_mask.shape != (ny, nx):
            raise ValueError(f"Continuum mask shape {cont_mask.shape} != ({ny}, {nx})")
        masked_pct = 100.0 * float(np.mean(cont_mask))

    raw_freqs = arr.attrs.get("band_freqs_mhz") if arr is not None else None
    if raw_freqs and len(raw_freqs) == n_freq:
        band_labels = [f"B{b} ({f:.0f} MHz)" for b, f in enumerate(raw_freqs)]
    else:
        band_labels = [f"Band {b}" for b in range(n_freq)]

    tiles = [
        (y0, min(y0 + tile_size, ny), x0, min(x0 + tile_size, nx))
        for y0 in range(0, ny, tile_size)
        for x0 in range(0, nx, tile_size)
    ]

    if rank == 0:
        print(
            f"[OPEN  ] mode={mode_label} backend={backend_label} | ranks={size} workers={workers}/rank | "
            f"shape={(n_time, n_freq, ny, nx)} chunks={chunks_desc} | tiles={len(tiles)} ({tile_size}x{tile_size}) | "
            f"rfi_sigma={rfi_sigma} edge_pad={edge_pad} max_r={max_radius_px if max_radius_px > 0 else 'off'} cont_mask={masked_pct:.2f}% wcs={'OK' if cel_wcs is not None else 'NONE'} | "
            f"open={t_open:.3f}s"
        )

    all_work = [(fi, ti, bounds) for fi in range(n_freq) for ti, bounds in enumerate(tiles)]
    my_work = all_work[rank::size]

    chi2_local = None if io_only else np.zeros((n_freq, ny, nx), dtype=np.float32)
    good_t_local = np.zeros((n_freq, n_time), dtype=np.int32)
    min_valid_local = np.full(n_freq, n_time, dtype=np.int32)
    io_sum_local = np.zeros(n_freq, dtype=np.float64)
    flt_sum_local = np.zeros(n_freq, dtype=np.float64)

    def _process_item(item: tuple[int, int, tuple[int, int, int, int]]) -> tuple[int, float, float, int, np.ndarray | None, int]:
        fi, _, (y0, y1, x0, x1) = item
        item_retries = 0
        tr0 = time.perf_counter()
        if backend == "raw-daos":
            assert raw_bands is not None
            half_tile = (y1 - y0) // 2
            for _attempt in range(3):
                try:
                    tile = raw_bands[fi].read_cutouts(
                        (n_time, ny, nx),
                        [(y0 + half_tile, x0 + half_tile)],
                        half=half_tile,
                        workers=1,
                    )[0]
                    break
                except Exception as _exc:
                    if _attempt == 2:
                        raise
                    item_retries += 1
                    print(f"[RETRY ] rank={rank} band={fi} y={y0}:{y1} x={x0}:{x1} attempt={_attempt+1} err={_exc}", flush=True)
                    time.sleep(0.25 * (_attempt + 1))
        else:
            for _attempt in range(3):
                try:
                    tile = arr[:, fi, y0:y1, x0:x1]
                    break
                except Exception as _exc:
                    if _attempt == 2:
                        raise
                    item_retries += 1
                    print(f"[RETRY ] rank={rank} band={fi} y={y0}:{y1} x={x0}:{x1} attempt={_attempt+1} err={_exc}", flush=True)
                    time.sleep(0.25 * (_attempt + 1))
        t_r = time.perf_counter() - tr0

        if io_only:
            _ = float(tile[0, 0, 0])
            return fi, t_r, 0.0, n_time, None, item_retries

        tf0 = time.perf_counter()
        valid_t = _select_valid_time_mask(tile, rfi_sigma)
        n_valid = int(np.sum(valid_t))
        if n_valid < 2:
            return fi, t_r, time.perf_counter() - tf0, n_valid, valid_t, item_retries

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            chi2_s = _fast_chisquare_gemm(tile, valid_t)
        del tile
        t_f = time.perf_counter() - tf0

        assert chi2_local is not None
        chi2_local[fi, y0:y1, x0:x1] = chi2_s
        return fi, t_r, t_f, n_valid, valid_t, item_retries

    comm.Barrier()
    t_search0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(_process_item, my_work))

    retries_local = 0
    for fi, t_r, t_f, n_valid, valid_t, item_retries in results:
        io_sum_local[fi] += t_r
        flt_sum_local[fi] += t_f
        retries_local += item_retries
        if not io_only and valid_t is not None:
            min_valid_local[fi] = min(min_valid_local[fi], n_valid)
            good_t_local[fi] += valid_t.astype(np.int32)

    io_sum_global = np.zeros_like(io_sum_local) if rank == 0 else None
    comm.Reduce(io_sum_local, io_sum_global, op=MPI.SUM, root=0)
    retries_total = int(comm.reduce(retries_local, op=MPI.SUM, root=0) or 0)

    chi2_global = None
    good_t_global = None
    min_valid_global = None
    flt_sum_global = None
    if not io_only:
        assert chi2_local is not None
        chi2_global = np.zeros_like(chi2_local) if rank == 0 else None
        good_t_global = np.zeros_like(good_t_local) if rank == 0 else None
        min_valid_global = np.zeros_like(min_valid_local) if rank == 0 else None
        flt_sum_global = np.zeros_like(flt_sum_local) if rank == 0 else None

        comm.Reduce(chi2_local, chi2_global, op=MPI.SUM, root=0)
        comm.Reduce(good_t_local, good_t_global, op=MPI.SUM, root=0)
        comm.Reduce(min_valid_local, min_valid_global, op=MPI.MIN, root=0)
        comm.Reduce(flt_sum_local, flt_sum_global, op=MPI.SUM, root=0)

    comm.Barrier()
    t_search = time.perf_counter() - t_search0

    total_gib = (n_time * n_freq * ny * nx * 4) / (1024**3)

    if io_only:
        max_rank_rss, max_node_rss = _collect_rss_gib(comm)
        if rank == 0:
            assert io_sum_global is not None
            for fi in range(n_freq):
                print(f"[BAND {fi}] io_sum={io_sum_global[fi]:.1f}s")
            print(
                f"[SUMMARY] mode=io-only backend={backend_label} (ranks={size}, workers={workers}) | "
                f"open={t_open:.3f}s | io_wall={t_search:.3f}s ({total_gib:.2f} GiB, {total_gib/t_search:.2f} GiB/s eff) | "
                f"io_sum={float(np.sum(io_sum_global)):.1f}s | retries={retries_total} | "
                f"max_rss={max_rank_rss:.1f} GiB/rank ({max_node_rss:.1f} GiB/node)"
            )
        return

    cand_meta = None
    band_good_t = None
    if rank == 0:
        assert io_sum_global is not None
        assert chi2_global is not None and good_t_global is not None and min_valid_global is not None and flt_sum_global is not None
        band_good_t = good_t_global >= (len(tiles) / 2.0)
        all_cands: list[tuple[float, int, int, int]] = []
        per_band_peaks = max(20, 2 * n_cands)

        for fi in range(n_freq):
            score_map = chi2_global[fi]
            if edge_pad > 0:
                score_map[:edge_pad, :] = 0
                score_map[-edge_pad:, :] = 0
                score_map[:, :edge_pad] = 0
                score_map[:, -edge_pad:] = 0
            if pb_mask is not None:
                score_map[pb_mask] = 0
            if cont_mask is not None:
                score_map[cont_mask] = 0

            work = score_map.copy()
            for _ in range(per_band_peaks):
                idx = int(np.argmax(work))
                cy, cx = divmod(idx, nx)
                val = float(work[cy, cx])
                if val <= 0:
                    break
                all_cands.append((val, fi, cy, cx))
                work[max(0, cy - 32) : cy + 32, max(0, cx - 32) : cx + 32] = 0

            print(
                f"[BAND {fi}] io_sum={io_sum_global[fi]:.1f}s | filter_sum={flt_sum_global[fi]:.1f}s | "
                f"valid_t={int(min_valid_global[fi])}/{n_time} | max_chi2={float(np.max(score_map)):.2f}",
                flush=True,
            )

        all_cands.sort(reverse=True)
        top: list[tuple[float, int, int, int, set[int]]] = []
        for score, fi, cy, cx in all_cands:
            matched = False
            for entry in top:
                if abs(cy - entry[2]) <= 16 and abs(cx - entry[3]) <= 16:
                    entry[4].add(fi)
                    matched = True
                    break
            if not matched and len(top) < n_cands:
                top.append((score, fi, cy, cx, {fi}))

        cand_meta = []
        for r, (score, fi, cy, cx, hit_set) in enumerate(top, 1):
            if cel_wcs is not None:
                sky = cel_wcs.pixel_to_world(cx, cy)
                coord_str = sky.to_string("hmsdms", precision=1)
                ra_deg, dec_deg = float(sky.ra.deg), float(sky.dec.deg)
            else:
                coord_str = "N/A"
                ra_deg, dec_deg = np.nan, np.nan
            cand_meta.append((r, score, fi, len(hit_set), cy, cx, coord_str, ra_deg, dec_deg))

        if plot_dir is not None and cand_meta:
            plot_dir.mkdir(parents=True, exist_ok=True)

    cand_meta, band_good_t, band_labels = comm.bcast((cand_meta, band_good_t, band_labels), root=0)

    if not cand_meta:
        if rank == 0:
            print("[CUTS4D] No valid candidates found.")
        return

    # Distribute 4D cutout reads and PNG rendering across MPI ranks
    my_cands = cand_meta[rank::size]
    local_cut_retries = 0
    local_records: list[tuple[int, float, int, int, int, int, str, float, float, int, float, int, tuple[int, ...]]] = []
    local_cuts: list[np.ndarray] = []

    comm.Barrier()
    tc0 = time.perf_counter()
    if my_cands:
        my_coords = [(c[4], c[5]) for c in my_cands]
        local_cuts, _, local_cut_retries = _fetch_cutouts(my_coords)
        for c, cut in zip(my_cands, local_cuts):
            r, score, fi, bands_hit, cy, cx, coord_str, ra_deg, dec_deg = c
            dyn_spec = cut[:, :, half, half]
            valid_b = band_good_t[fi]
            peak_t = int(np.argmax(np.where(valid_b, np.abs(dyn_spec[:, fi]), -1.0)))
            peak_flux = float(dyn_spec[peak_t, fi])
            local_records.append(
                (r, score, fi, bands_hit, cy, cx, coord_str, ra_deg, dec_deg, peak_t, peak_flux, cut.nbytes, cut.shape)
            )
    comm.Barrier()
    t_cuts = time.perf_counter() - tc0

    tp0 = time.perf_counter()
    if plot_dir is not None and my_cands:
        for rec, cut in zip(local_records, local_cuts):
            r, score, fi, bands_hit, cy, cx, coord_str, _, _, peak_t, peak_flux, _, _ = rec
            out_png = plot_dir / f"cand_{r:02d}_b{fi}_y{cy}_x{cx}.png"
            _save_candidate_plot(
                out_png, r, fi, bands_hit, cy, cx, coord_str, score, peak_t, peak_flux, cut, band_good_t, half, band_labels
            )
    comm.Barrier()
    t_plots = time.perf_counter() - tp0

    del local_cuts
    cut_retries_tot = int(comm.reduce(local_cut_retries, op=MPI.SUM, root=0) or 0)
    gathered_records = comm.gather(local_records, root=0)
    max_rank_rss, max_node_rss = _collect_rss_gib(comm)

    if rank != 0:
        return

    retries_total += cut_retries_tot
    all_records = sorted([rec for sub in (gathered_records or []) for rec in sub], key=lambda x: x[0])
    cuts_gib = sum(rec[11] for rec in all_records) / (1024**3)
    cut_shape = all_records[0][12]
    t_total = t_open + t_search + t_cuts + t_plots

    print(
        f"[CUTS4D] count={len(all_records)} shape={cut_shape} | "
        f"vol={cuts_gib:.2f} GiB | wall={t_cuts:.3f}s ({cuts_gib/t_cuts:.2f} GiB/s)"
    )
    print(
        f"[SUMMARY] mode=full backend={backend_label} (ranks={size}, workers={workers}) | open={t_open:.3f}s | "
        f"search={t_search:.3f}s ({total_gib:.2f} GiB, {total_gib/t_search:.2f} GiB/s eff) | "
        f"cuts={t_cuts:.3f}s ({cuts_gib:.2f} GiB, {cuts_gib/t_cuts:.2f} GiB/s) | "
        f"plots={t_plots:.3f}s | total={t_total:.3f}s | retries={retries_total} | "
        f"max_rss={max_rank_rss:.1f} GiB/rank ({max_node_rss:.1f} GiB/node)"
    )

    print("\nTop Fast / Sub-Band Transient Candidates:")
    print(
        f"{'Rank':>4} | {'Band':>4} | {'Hits':>4} | {'Y':>5} | {'X':>5} | "
        f"{'RA / Dec (ICRS)':<27} | {'Chi2':>7} | {'Peak (mJy/b)':>12} | {'Peak t':>6}"
    )

    csv_rows: list[dict[str, object]] = []
    for r, score, fi, bands_hit, cy, cx, coord_str, ra_deg, dec_deg, peak_t, peak_flux, _, _ in all_records:
        print(
            f"{r:4d} | {fi:4d} | {bands_hit:>2d}/{n_freq:<1d} | {cy:5d} | {cx:5d} | "
            f"{coord_str:<27} | {score:7.2f} | {peak_flux * 1e3:12.2f} | {peak_t:6d}"
        )
        csv_rows.append(
            {
                "rank": r,
                "subband": fi,
                "bands_hit": bands_hit,
                "y": cy,
                "x": cx,
                "ra_deg": ra_deg,
                "dec_deg": dec_deg,
                "coord_icrs": coord_str,
                "chi2": score,
                "peak_flux_mjy": peak_flux * 1e3,
                "peak_t_idx": peak_t,
            }
        )

    if plot_dir is not None:
        csv_path = plot_dir / "candidates.csv"
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f"\n[PLOTS ] Saved {len(all_records)} candidate PNGs and {csv_path}")


def main() -> None:
    sys.stdout.reconfigure(line_buffering=True)
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["zarr-daos", "zarr-lustre", "raw-daos"], default="zarr-daos")
    p.add_argument("--prefix", type=str, default="vaster_4d")
    p.add_argument("--pool", type=str, default="nextgenio")
    p.add_argument("--cont", type=str, default=None)
    p.add_argument("--zarr-path", type=Path, default=None, help="Path to Zarr store on Lustre (for --backend zarr-lustre)")
    p.add_argument("--n-time", type=int, default=1800, help="Time steps (used by --backend raw-daos)")
    p.add_argument("--n-freq", type=int, default=8, help="Sub-bands (used by --backend raw-daos)")
    p.add_argument("--ny", type=int, default=3584, help="Image Y size (used by --backend raw-daos)")
    p.add_argument("--nx", type=int, default=3584, help="Image X size (used by --backend raw-daos)")
    p.add_argument("--wcs-fits", type=Path, default=None)
    p.add_argument("--continuum-fits", type=Path, default=None)
    p.add_argument("--mask-thresh-mjy", type=float, default=10.0)
    p.add_argument("--mask-radius", type=int, default=24)
    p.add_argument("--rfi-sigma", type=float, default=5.0)
    p.add_argument("--candidates", type=int, default=15)
    p.add_argument("--edge-pad", type=int, default=128)
    p.add_argument("--max-radius-px", type=int, default=0, help="Circular PB mask radius in px (0=off)")
    p.add_argument("--tile-size", type=int, default=512)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--cutout-workers", type=int, default=8, help="DAOSRawCube worker threads for 4D cutouts")
    p.add_argument("--plot-dir", type=Path, default=Path("vaster_4d_candidates_mpi"))
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--io-only", action="store_true", help="Benchmark tile reads only (skip VASTER Filter and cutouts)")
    p.add_argument("--cutouts-only", action="store_true", help="Benchmark 4D cutouts only from --coords-csv")
    p.add_argument("--coords-csv", type=Path, default=None, help="candidates.csv path for --cutouts-only")
    args = p.parse_args()

    if args.io_only and args.cutouts_only:
        p.error("Choose either --io-only or --cutouts-only, not both")
    if args.cutouts_only and args.coords_csv is None:
        p.error("--coords-csv is required when using --cutouts-only")

    store = None
    raw_bands = None
    try:
        if args.backend == "zarr-lustre":
            if args.zarr_path is None:
                p.error("--zarr-path is required for --backend zarr-lustre")
            store = LocalStore(str(args.zarr_path))
        elif args.backend == "zarr-daos":
            if not args.cont:
                p.error("--cont is required for --backend zarr-daos")
            store = DAOSArrayStore(pool=args.pool, cont=args.cont, prefix=args.prefix, read_only=True)
        elif args.backend == "raw-daos":
            if not args.cont:
                p.error("--cont is required for --backend raw-daos")
            raw_bands = [
                DAOSRawCube(pool=args.pool, cont=args.cont, prefix=f"{args.prefix}_b{fi}", read_only=True)
                for fi in range(args.n_freq)
            ]

        search_subbands_mpi(
            backend=args.backend,
            store=store,
            raw_bands=raw_bands,
            raw_shape=(args.n_time, args.n_freq, args.ny, args.nx),
            n_cands=args.candidates,
            edge_pad=max(args.edge_pad, 64),
            max_radius_px=max(args.max_radius_px, 0),
            tile_size=args.tile_size,
            workers=args.workers,
            cutout_workers=args.cutout_workers,
            rfi_sigma=args.rfi_sigma,
            continuum_fits=args.continuum_fits,
            mask_thresh_mjy=args.mask_thresh_mjy,
            mask_radius=args.mask_radius,
            wcs_fits=args.wcs_fits,
            plot_dir=None if args.no_plots else args.plot_dir,
            io_only=args.io_only,
            cutouts_only=args.cutouts_only,
            coords_csv=args.coords_csv,
        )
    finally:
        if store is not None and hasattr(store, "close"):
            store.close()
        if raw_bands is not None:
            for rb in raw_bands:
                rb.close()


if __name__ == "__main__":
    main()
