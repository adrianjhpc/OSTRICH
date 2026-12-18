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
import math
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


def _parse_burst_widths(spec: str | None) -> tuple[int, ...]:
    if not spec:
        return ()
    return tuple(sorted({int(tok.strip()) for tok in spec.split(",") if tok.strip() and int(tok.strip()) >= 1}))


def _compute_cutout_spatial_metrics(
    cut: np.ndarray,
    fi: int,
    peak_t: int,
    valid_b: np.ndarray,
    half: int,
    burst_w: int,
    trig: str,
) -> tuple[float, float, float]:
    """Return (stamp_snr, ring_ext_frac, max_ray_frac) from burst-averaged or peak-frame 2D cutout."""
    n_time = cut.shape[0]
    if trig in ("burst", "both") and burst_w > 1:
        lo = max(0, peak_t - burst_w // 2)
        hi = min(n_time, lo + burst_w)
        lo = max(0, hi - burst_w)
        sel = valid_b[lo:hi]
        stamp = np.nanmean(cut[lo:hi, fi][sel], axis=0) if np.any(sel) else cut[peak_t, fi]
    else:
        stamp = cut[peak_t, fi]

    ny_c, nx_c = stamp.shape
    yy, xx = np.ogrid[:ny_c, :nx_c]
    dy = yy - half
    dx = xx - half
    rr2 = dy * dy + dx * dx
    r_ann_hi = min(56, max(20, half - 2))
    ann = stamp[(rr2 >= 16 * 16) & (rr2 <= r_ann_hi * r_ann_hi)]
    ann = ann[np.isfinite(ann)]
    if ann.size < 16 or not np.isfinite(stamp[half, half]):
        return 0.0, 1.0, 1.0
    med = float(np.median(ann))
    mad = 1.4826 * float(np.median(np.abs(ann - med)))
    amp = float(stamp[half, half]) - med
    stamp_snr = amp / mad if mad > 0 else 0.0
    r_ring_hi = min(44, max(18, half - 2))
    ring = stamp[(rr2 >= 14 * 14) & (rr2 <= r_ring_hi * r_ring_hi)]
    ring = ring[np.isfinite(ring)] - med
    if amp <= 0 or ring.size == 0:
        return stamp_snr, 1.0, 1.0
    ring_ext_frac = float(np.mean(ring >= 0.5 * amp))

    r_ray_hi = min(48, max(18, half - 2))
    ray_mask = (rr2 >= 14 * 14) & (rr2 <= r_ray_hi * r_ray_hi) & np.isfinite(stamp)
    ray_vals = stamp[ray_mask] - med
    if ray_vals.size == 0:
        return stamp_snr, ring_ext_frac, 1.0
    theta_ray = np.arctan2(
        np.broadcast_to(dy, stamp.shape)[ray_mask],
        np.broadcast_to(dx, stamp.shape)[ray_mask],
    ) % np.pi
    half_sec = math.radians(5.0)
    best_ray_mean = -1e9
    for deg in range(0, 180, 5):
        c = math.radians(deg)
        d = np.abs(theta_ray - c)
        d = np.minimum(d, np.pi - d)
        sel_r = d <= half_sec
        if np.any(sel_r):
            m_val = float(np.mean(ray_vals[sel_r]))
            if m_val > best_ray_mean:
                best_ray_mean = m_val
    max_ray_frac = best_ray_mean / amp if best_ray_mean > -1e8 else 0.0
    return stamp_snr, ring_ext_frac, max_ray_frac


def _count_coincident_bands(
    cut: np.ndarray,
    peak_t: int,
    band_good_t: np.ndarray,
    half: int,
    burst_w: int,
    trig: str,
    snr_thresh: float = 3.5,
) -> int:
    """Count sub-bands simultaneously exceeding snr_thresh in the burst window at center pixel."""
    n_time, n_freq = cut.shape[0], cut.shape[1]
    w = max(1, burst_w) if trig in ("burst", "both") else 1
    lo = max(0, peak_t - w // 2)
    hi = min(n_time, lo + w)
    lo = max(0, hi - w)
    bg_pad = max(12, w)
    coinc = 0
    for b in range(n_freq):
        lc = cut[:, b, half, half]
        vb = band_good_t[b] & np.isfinite(lc)
        on_mask = vb[lo:hi]
        n_on = int(np.sum(on_mask))
        if n_on == 0:
            continue
        loc_lo, loc_hi = max(0, lo - 150), min(n_time, hi + 150)
        bg_idx = np.zeros(n_time, dtype=bool)
        bg_idx[loc_lo:loc_hi] = vb[loc_lo:loc_hi]
        bg_idx[lo:hi] = False
        if int(np.sum(bg_idx)) < 24:
            bg_idx = vb.copy()
            bg_idx[lo:hi] = False
        if int(np.sum(bg_idx)) < 8:
            continue
        bg_vals = lc[bg_idx]
        med = float(np.median(bg_vals))
        mad = 1.4826 * float(np.median(np.abs(bg_vals - med)))
        if mad <= 0:
            continue
        on_mean = float(np.mean(lc[lo:hi][on_mask]))
        z_plain = (on_mean - med) / (mad / math.sqrt(n_on))
        fl_mask = np.zeros(n_time, dtype=bool)
        fl_mask[max(0, lo - bg_pad) : lo] = vb[max(0, lo - bg_pad) : lo]
        fl_mask[hi : min(n_time, hi + bg_pad)] = vb[hi : min(n_time, hi + bg_pad)]
        n_fl = int(np.sum(fl_mask))
        if n_fl >= 6:
            fl_mean = float(np.mean(lc[fl_mask]))
            z_det = (on_mean - fl_mean) / (mad * math.sqrt(1.0 / n_on + 1.0 / n_fl))
            z_band = min(z_plain, z_det)
        else:
            z_band = z_plain
        if z_band >= snr_thresh:
            coinc += 1
    return coinc


def _fast_chisquare_gemm(
    tile: np.ndarray,
    valid_t: np.ndarray,
    window_size: int = 299,
    step: int = 69,
    chunk_t: int = 4,
    burst_widths: tuple[int, ...] = (),
    split_burst: bool = False,
) -> np.ndarray | tuple[np.ndarray, ...]:
    """Streaming, L3-resident VASTER chi-square + optional detrended positive boxcar burst finder."""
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
        chi2_fb = np.nan_to_num(flt.map, nan=0.0, posinf=0.0, neginf=0.0)
        if not burst_widths:
            return chi2_fb
        z_f = np.zeros((ny, nx), dtype=np.float32)
        z_t = np.zeros((ny, nx), dtype=np.int32)
        z_w = np.zeros((ny, nx), dtype=np.int16)
        if split_burst:
            return chi2_fb, z_f, z_t, z_w, z_f.copy(), z_t.copy(), z_w.copy()
        return chi2_fb, z_f, z_t, z_w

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

    min_bg = 12 if n_valid >= 120 else 6
    active_specs: list[tuple[int, int, int, int, np.float32, np.float32, np.float32, bool]] = []
    for w in sorted({int(x) for x in burst_widths if int(x) >= 1}):
        bg = max(min_bg, w)
        L = w + 2 * bg
        if L <= n_valid:
            stride = 1 if w <= 3 else max(1, w // 2)
            alpha = np.float32(w / (2.0 * bg))
            inv_norm = np.float32(1.0 / math.sqrt(w * (1.0 + w / (2.0 * bg))))
            inv_plain = np.float32(1.0 / math.sqrt(w))
            is_short = (not split_burst) or (w <= 6)
            active_specs.append((w, bg, L, stride, alpha, inv_norm, inv_plain, is_short))

    if active_specs:
        R = max(spec[2] for spec in active_specs) + 1
        P = np.zeros((R, ny, nx), dtype=np.float32)
        best_snr = np.zeros((ny, nx), dtype=np.float32)
        best_t = np.zeros((ny, nx), dtype=np.int32)
        best_w = np.zeros((ny, nx), dtype=np.int16)
        med_snr = np.zeros((ny, nx), dtype=np.float32) if split_burst else None
        med_t = np.zeros((ny, nx), dtype=np.int32) if split_burst else None
        med_w = np.zeros((ny, nx), dtype=np.int16) if split_burst else None
        tmp_on = np.empty((ny, nx), dtype=np.float32)
        tmp_bg = np.empty((ny, nx), dtype=np.float32)
        tmp_plain = np.empty((ny, nx), dtype=np.float32)
        k_frame = 0
    else:
        P = best_snr = best_t = best_w = med_snr = med_t = med_w = tmp_on = tmp_bg = tmp_plain = None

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
        if active_specs:
            b_finite = bool(np.isfinite(b).all())
            for ti in range(tc):
                k_frame += 1
                cur = k_frame % R
                prev = (k_frame - 1) % R
                zf = b[ti] if b_finite else np.nan_to_num(b[ti], nan=0.0, posinf=0.0, neginf=0.0)
                np.add(P[prev], zf, out=P[cur])
                for w, bg, L, stride, alpha, inv_norm, inv_plain, is_short in active_specs:
                    if k_frame >= L and (k_frame - L) % stride == 0:
                        i_r1 = cur
                        i_r0 = (k_frame - bg) % R
                        i_l1 = (k_frame - bg - w) % R
                        i_l0 = (k_frame - L) % R
                        np.subtract(P[i_r0], P[i_l1], out=tmp_on)
                        np.multiply(tmp_on, inv_plain, out=tmp_plain)
                        np.subtract(P[i_r1], P[i_r0], out=tmp_bg)
                        tmp_bg += P[i_l1]
                        tmp_bg -= P[i_l0]
                        tmp_bg *= alpha
                        np.subtract(tmp_on, tmp_bg, out=tmp_on)
                        tmp_on *= inv_norm
                        np.minimum(tmp_on, tmp_plain, out=tmp_on)
                        tgt_snr = best_snr if is_short else med_snr
                        tgt_t = best_t if is_short else med_t
                        tgt_w = best_w if is_short else med_w
                        better = tmp_on > tgt_snr
                        if better.any():
                            tgt_snr[better] = tmp_on[better]
                            tgt_t[better] = int(valid_idx[k_frame - bg - (w // 2) - 1])
                            tgt_w[better] = w
        np.multiply(b, b, out=b)
        chi2_acc += b.sum(axis=0, dtype=np.float64)

    chi2_map = np.nan_to_num((chi2_acc / (n_valid - 1)).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if not burst_widths:
        return chi2_map
    if best_snr is None:
        best_snr = np.zeros((ny, nx), dtype=np.float32)
        best_t = np.zeros((ny, nx), dtype=np.int32)
        best_w = np.zeros((ny, nx), dtype=np.int16)
    if split_burst:
        if med_snr is None:
            med_snr = np.zeros((ny, nx), dtype=np.float32)
            med_t = np.zeros((ny, nx), dtype=np.int32)
            med_w = np.zeros((ny, nx), dtype=np.int16)
        return chi2_map, best_snr, best_t, best_w, med_snr, med_t, med_w
    return chi2_map, best_snr, best_t, best_w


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
    burst_snr: float = 0.0,
    burst_w: int = 0,
    trigger: str = "chi2",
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

    t_axis = np.arange(n_time)
    if burst_w > 0 and burst_snr > 0:
        ax_lc = fig.add_subplot(gs[1, 0])
        ax_zm = fig.add_subplot(gs[1, 1])
    else:
        ax_lc = fig.add_subplot(gs[1, :])
        ax_zm = None

    for b in range(n_freq):
        lw = 1.8 if b == fi else 0.9
        alpha = 1.0 if b == fi else 0.65
        ax_lc.plot(t_axis, dyn_masked[:, b], label=f"{band_labels[b]}" + (" *" if b == fi else ""), lw=lw, alpha=alpha)
    ax_lc.axvline(peak_t, color="black", ls="--", lw=1.0, alpha=0.8, label=f"Peak t={peak_t}")
    ax_lc.axhline(0.0, color="gray", lw=0.6, alpha=0.6)
    ax_lc.set_title("Sub-Band Light Curves (* = triggering band)")
    ax_lc.set_xlabel("Time index")
    ax_lc.set_ylabel("Flux (mJy/beam)")
    ax_lc.legend(loc="upper right", ncol=min(n_freq + 1, 3 if ax_zm is not None else 5), fontsize=8)
    ax_lc.grid(True, alpha=0.25)

    if ax_zm is not None:
        pad = max(25, 4 * burst_w)
        t0, t1 = max(0, peak_t - pad), min(n_time, peak_t + pad + 1)
        for b in range(n_freq):
            lw = 2.0 if b == fi else 0.8
            alpha = 1.0 if b == fi else 0.45
            ax_zm.plot(t_axis[t0:t1], dyn_masked[t0:t1, b], lw=lw, alpha=alpha)
        ax_zm.axvspan(max(0, peak_t - burst_w / 2.0), min(n_time, peak_t + burst_w / 2.0), color="gold", alpha=0.28, label=f"W={burst_w}f")
        ax_zm.axvline(peak_t, color="black", ls="--", lw=1.0, alpha=0.8)
        ax_zm.axhline(0.0, color="gray", lw=0.6, alpha=0.6)
        ax_zm.set_title(f"Burst Zoom (t={peak_t} ± {pad}, {burst_snr:.1f}σ, W={burst_w}f)")
        ax_zm.set_xlabel("Time index")
        ax_zm.set_ylabel("Flux (mJy/beam)")
        ax_zm.legend(loc="upper right", fontsize=8)
        ax_zm.grid(True, alpha=0.25)

    burst_tag = f" | Burst={burst_snr:.1f}σ (W={burst_w}f, {trigger})" if burst_snr > 0 else ""
    fig.suptitle(
        f"Candidate #{rank_idx} | {coord_str} | (Y={cy}, X={cx}) | "
        f"Band {fi} ({bands_hit}/{n_freq}) | Chi2={score:.2f}{burst_tag} | Peak={peak_flux_jy * 1e3:.2f} mJy/b",
        fontsize=10.5,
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
    burst_widths: tuple[int, ...] = (),
    n_burst_cands: int | None = None,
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
            per_band = DAOSRawCube.read_cutouts_4d(
                raw_bands, (n_time, ny, nx), coords, half=half, workers_per_band=max(2, cutout_workers // 2)
            )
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

    use_burst = bool(burst_widths) and not io_only
    use_split_burst = use_burst and any(w <= 6 for w in burst_widths) and any(w > 6 for w in burst_widths)
    chi2_local = None if io_only else np.zeros((n_freq, ny, nx), dtype=np.float32)
    burst_snr_local = np.zeros((n_freq, ny, nx), dtype=np.float32) if use_burst else None
    burst_t_local = np.zeros((n_freq, ny, nx), dtype=np.int32) if use_burst else None
    burst_w_local = np.zeros((n_freq, ny, nx), dtype=np.int16) if use_burst else None
    med_snr_local = np.zeros((n_freq, ny, nx), dtype=np.float32) if use_split_burst else None
    med_t_local = np.zeros((n_freq, ny, nx), dtype=np.int32) if use_split_burst else None
    med_w_local = np.zeros((n_freq, ny, nx), dtype=np.int16) if use_split_burst else None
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
            if use_split_burst:
                chi2_s, bsnr_s, bt_s, bw_s, msnr_s, mt_s, mw_s = _fast_chisquare_gemm(
                    tile, valid_t, burst_widths=burst_widths, split_burst=True
                )
            elif use_burst:
                chi2_s, bsnr_s, bt_s, bw_s = _fast_chisquare_gemm(tile, valid_t, burst_widths=burst_widths)
            else:
                chi2_s = _fast_chisquare_gemm(tile, valid_t)
        del tile
        t_f = time.perf_counter() - tf0

        assert chi2_local is not None
        chi2_local[fi, y0:y1, x0:x1] = chi2_s
        if use_burst:
            assert burst_snr_local is not None and burst_t_local is not None and burst_w_local is not None
            burst_snr_local[fi, y0:y1, x0:x1] = bsnr_s
            burst_t_local[fi, y0:y1, x0:x1] = bt_s
            burst_w_local[fi, y0:y1, x0:x1] = bw_s
        if use_split_burst:
            assert med_snr_local is not None and med_t_local is not None and med_w_local is not None
            med_snr_local[fi, y0:y1, x0:x1] = msnr_s
            med_t_local[fi, y0:y1, x0:x1] = mt_s
            med_w_local[fi, y0:y1, x0:x1] = mw_s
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
        burst_snr_global = np.zeros_like(burst_snr_local) if (use_burst and rank == 0) else None
        burst_t_global = np.zeros_like(burst_t_local) if (use_burst and rank == 0) else None
        burst_w_global = np.zeros_like(burst_w_local) if (use_burst and rank == 0) else None
        med_snr_global = np.zeros_like(med_snr_local) if (use_split_burst and rank == 0) else None
        med_t_global = np.zeros_like(med_t_local) if (use_split_burst and rank == 0) else None
        med_w_global = np.zeros_like(med_w_local) if (use_split_burst and rank == 0) else None
        if use_burst:
            comm.Reduce(burst_snr_local, burst_snr_global, op=MPI.SUM, root=0)
            comm.Reduce(burst_t_local, burst_t_global, op=MPI.SUM, root=0)
            comm.Reduce(burst_w_local, burst_w_global, op=MPI.SUM, root=0)
        if use_split_burst:
            comm.Reduce(med_snr_local, med_snr_global, op=MPI.SUM, root=0)
            comm.Reduce(med_t_local, med_t_global, op=MPI.SUM, root=0)
            comm.Reduce(med_w_local, med_w_global, op=MPI.SUM, root=0)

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

            b_msg = ""
            if use_burst:
                assert burst_snr_global is not None
                for bm in ([burst_snr_global[fi], med_snr_global[fi]] if use_split_burst else [burst_snr_global[fi]]):
                    if edge_pad > 0:
                        bm[:edge_pad, :] = 0
                        bm[-edge_pad:, :] = 0
                        bm[:, :edge_pad] = 0
                        bm[:, -edge_pad:] = 0
                    if pb_mask is not None:
                        bm[pb_mask] = 0
                    if cont_mask is not None:
                        bm[cont_mask] = 0
                if use_split_burst:
                    b_msg = f" | max_short={float(np.max(burst_snr_global[fi])):.2f}σ | max_med={float(np.max(med_snr_global[fi])):.2f}σ"
                else:
                    b_msg = f" | max_burst={float(np.max(burst_snr_global[fi])):.2f}σ"
            print(
                f"[BAND {fi}] io_sum={io_sum_global[fi]:.1f}s | filter_sum={flt_sum_global[fi]:.1f}s | "
                f"valid_t={int(min_valid_global[fi])}/{n_time} | max_chi2={float(np.max(score_map)):.2f}{b_msg}",
                flush=True,
            )

        all_cands.sort(reverse=True)
        # [chi2, fi, cy, cx, hit_set, burst_snr, burst_w, burst_t, trigger]
        top: list[list[object]] = []
        for score, fi, cy, cx in all_cands:
            matched = False
            for entry in top:
                if abs(cy - int(entry[2])) <= 16 and abs(cx - int(entry[3])) <= 16:
                    entry[4].add(fi)  # type: ignore[union-attr]
                    matched = True
                    break
            if not matched and len(top) < n_cands:
                bs = float(burst_snr_global[fi, cy, cx]) if use_burst else 0.0
                bw = int(burst_w_global[fi, cy, cx]) if use_burst else 0
                bt = int(burst_t_global[fi, cy, cx]) if use_burst else -1
                if use_split_burst and float(med_snr_global[fi, cy, cx]) > bs:
                    bs = float(med_snr_global[fi, cy, cx])
                    bw = int(med_w_global[fi, cy, cx])
                    bt = int(med_t_global[fi, cy, cx])
                top.append([score, fi, cy, cx, {fi}, bs, bw, bt, "chi2"])

        if use_burst:
            assert burst_snr_global is not None and burst_t_global is not None and burst_w_global is not None
            n_b_keep = n_cands if n_burst_cands is None else max(0, int(n_burst_cands))

            def _extract_burst_pool(snr_map, w_map, t_map, limit: int) -> list[list[object]]:
                if limit <= 0:
                    return []
                per_band_b = max(20, 2 * limit)
                peaks: list[tuple[float, int, int, int, int, int]] = []
                for fi_b in range(n_freq):
                    bwork = snr_map[fi_b].copy()
                    for _ in range(per_band_b):
                        idx_b = int(np.argmax(bwork))
                        cy_b, cx_b = divmod(idx_b, nx)
                        val_b = float(bwork[cy_b, cx_b])
                        if val_b <= 0:
                            break
                        peaks.append((val_b, fi_b, cy_b, cx_b, int(w_map[fi_b, cy_b, cx_b]), int(t_map[fi_b, cy_b, cx_b])))
                        bwork[max(0, cy_b - 32) : cy_b + 32, max(0, cx_b - 32) : cx_b + 32] = 0
                peaks.sort(reverse=True)
                pool: list[list[object]] = []
                for bsnr_p, fi_p, cy_p, cx_p, bw_p, bt_p in peaks:
                    hit_p = False
                    for e in pool:
                        if abs(cy_p - int(e[2])) <= 16 and abs(cx_p - int(e[3])) <= 16:
                            if abs(bt_p - int(e[7])) <= max(bw_p, int(e[6]), 6):
                                e[4].add(fi_p)  # type: ignore[union-attr]
                            hit_p = True
                            break
                    if not hit_p and len(pool) < limit:
                        pool.append([float(chi2_global[fi_p, cy_p, cx_p]), fi_p, cy_p, cx_p, {fi_p}, bsnr_p, bw_p, bt_p, "burst"])
                return pool

            if use_split_burst:
                n_short = max(1, int(math.ceil(0.6 * n_b_keep))) if n_b_keep > 0 else 0
                n_med = max(0, n_b_keep - n_short)
                burst_top = _extract_burst_pool(burst_snr_global, burst_w_global, burst_t_global, n_short)
                med_top = _extract_burst_pool(med_snr_global, med_w_global, med_t_global, n_med)
                for mentry in med_top:
                    if not any(abs(int(mentry[2]) - int(e[2])) <= 16 and abs(int(mentry[3]) - int(e[3])) <= 16 for e in burst_top):
                        burst_top.append(mentry)
            else:
                burst_top = _extract_burst_pool(burst_snr_global, burst_w_global, burst_t_global, n_b_keep)

            for bentry in burst_top:
                merged = False
                for entry in top:
                    if abs(int(bentry[2]) - int(entry[2])) <= 16 and abs(int(bentry[3]) - int(entry[3])) <= 16:
                        if int(entry[7]) >= 0 and abs(int(bentry[7]) - int(entry[7])) <= max(int(bentry[6]), int(entry[6]), 6):
                            entry[4].update(bentry[4])  # type: ignore[union-attr]
                        if float(bentry[5]) > float(entry[5]):
                            entry[5], entry[6], entry[7] = bentry[5], bentry[6], bentry[7]
                        entry[8] = "both"
                        merged = True
                        break
                if not merged:
                    top.append(bentry)

        cand_meta = []
        for r, entry in enumerate(top, 1):
            score, fi, cy, cx, hit_set, bsnr, bw, bt, trig = entry
            if cel_wcs is not None:
                sky = cel_wcs.pixel_to_world(int(cx), int(cy))
                coord_str = sky.to_string("hmsdms", precision=1)
                ra_deg, dec_deg = float(sky.ra.deg), float(sky.dec.deg)
            else:
                coord_str = "N/A"
                ra_deg, dec_deg = np.nan, np.nan
            cand_meta.append((r, float(score), int(fi), len(hit_set), int(cy), int(cx), coord_str, ra_deg, dec_deg, float(bsnr), int(bw), int(bt), str(trig)))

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
            r, score, fi, bands_hit, cy, cx, coord_str, ra_deg, dec_deg, bsnr, bw, bt, trig = c
            dyn_spec = cut[:, :, half, half]
            valid_b = band_good_t[fi]
            if trig in ("burst", "both") and 0 <= bt < n_time:
                lo, hi = max(0, bt - max(1, bw)), min(n_time, bt + max(1, bw) + 1)
                win = np.where(valid_b[lo:hi], dyn_spec[lo:hi, fi], -np.inf)
                peak_t = lo + int(np.argmax(win)) if np.isfinite(win).any() else bt
            else:
                peak_t = int(np.argmax(np.where(valid_b, np.abs(dyn_spec[:, fi]), -1.0)))
            peak_flux = float(dyn_spec[peak_t, fi])
            stamp_snr, ring_ext_frac, max_ray_frac = _compute_cutout_spatial_metrics(cut, fi, peak_t, valid_b, half, bw, trig)
            coinc_bands = _count_coincident_bands(cut, peak_t, band_good_t, half, bw, trig)
            local_records.append(
                (r, score, fi, bands_hit, cy, cx, coord_str, ra_deg, dec_deg, peak_t, peak_flux, cut.nbytes, cut.shape, bsnr, bw, bt, trig, stamp_snr, ring_ext_frac, max_ray_frac, coinc_bands)
            )
    comm.Barrier()
    t_cuts = time.perf_counter() - tc0

    tp0 = time.perf_counter()
    if plot_dir is not None and my_cands:
        for rec, cut in zip(local_records, local_cuts):
            r, score, fi, bands_hit, cy, cx, coord_str, _, _, peak_t, peak_flux, _, _, bsnr, bw, bt, trig, _, _, _, _ = rec
            out_png = plot_dir / f"cand_{r:02d}_b{fi}_y{cy}_x{cx}.png"
            _save_candidate_plot(
                out_png, r, fi, bands_hit, cy, cx, coord_str, score, peak_t, peak_flux, cut, band_good_t, half, band_labels,
                burst_snr=bsnr, burst_w=bw, trigger=trig,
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
    if use_burst:
        print(
            f"{'Rank':>4} | {'Trig':<5} | {'Band':>4} | {'Hits':>4} | {'Y':>5} | {'X':>5} | "
            f"{'RA / Dec (ICRS)':<27} | {'Chi2':>6} | {'Burst':>6} | {'W':>3} | {'Peak (mJy/b)':>12} | {'Peak t':>6}"
        )
    else:
        print(
            f"{'Rank':>4} | {'Band':>4} | {'Hits':>4} | {'Y':>5} | {'X':>5} | "
            f"{'RA / Dec (ICRS)':<27} | {'Chi2':>7} | {'Peak (mJy/b)':>12} | {'Peak t':>6}"
        )

    csv_rows: list[dict[str, object]] = []
    for r, score, fi, bands_hit, cy, cx, coord_str, ra_deg, dec_deg, peak_t, peak_flux, _, _, bsnr, bw, bt, trig, stamp_snr, ring_ext_frac, max_ray_frac, coinc_bands in all_records:
        if use_burst:
            print(
                f"{r:4d} | {trig:<5} | {fi:4d} | {bands_hit:>2d}/{n_freq:<1d} | {cy:5d} | {cx:5d} | "
                f"{coord_str:<27} | {score:6.2f} | {bsnr:5.1f}σ | {bw:3d} | {peak_flux * 1e3:12.2f} | {peak_t:6d}"
            )
        else:
            print(
                f"{r:4d} | {fi:4d} | {bands_hit:>2d}/{n_freq:<1d} | {cy:5d} | {cx:5d} | "
                f"{coord_str:<27} | {score:7.2f} | {peak_flux * 1e3:12.2f} | {peak_t:6d}"
            )
        row: dict[str, object] = {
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
            "stamp_snr": round(stamp_snr, 2),
            "ring_ext_frac": round(ring_ext_frac, 4),
            "max_ray_frac": round(max_ray_frac, 4),
            "coinc_bands": coinc_bands,
        }
        if use_burst:
            row["burst_snr"] = bsnr
            row["burst_width"] = bw
            row["burst_t_idx"] = bt
            row["trigger"] = trig
        csv_rows.append(row)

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
    p.add_argument("--burst-widths", type=str, default="", help="Comma-separated boxcar widths in frames (e.g. 1,3,6,18,36)")
    p.add_argument("--burst-candidates", type=int, default=None, help="Max additional burst-triggered candidates (default: --candidates)")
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
            burst_widths=_parse_burst_widths(args.burst_widths),
            n_burst_cands=args.burst_candidates,
        )
    finally:
        if store is not None and hasattr(store, "close"):
            store.close()
        if raw_bands is not None:
            for rb in raw_bands:
                rb.close()


if __name__ == "__main__":
    main()
