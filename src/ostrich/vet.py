"""Automated transient candidate triage and multi-wavelength catalog cross-matching."""
from __future__ import annotations

import csv
import io
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord

from ostrich.archives.casda import _ensure_ca_bundle
from ostrich.config import load_profile

VIZIER_MIRRORS = (
    "vizier.cds.unistra.fr",
    "vizier.cfa.harvard.edu",
    "vizier.idia.ac.za",
)

SIMBAD_TAP_MIRRORS = (
    ("simbad.cds.unistra.fr", "https://simbad.cds.unistra.fr/simbad/sim-tap/sync"),
    ("simbad.harvard.edu", "https://simbad.harvard.edu/simbad/sim-tap/sync"),
)

# (label, VizieR catalog ID, primary filter flux col, candidate flux cols in mJy)
RADIO_CATALOGS: list[tuple[str, str, str, tuple[str, ...]]] = [
    ("RACS-low", "J/other/PASA/38.58/galcut", "Ftot", ("Ftot", "Fpeak", "Stot")),
    ("RACS-mid", "J/other/PASA/41.3", "Ftot", ("Ftot", "Fpeak", "Stot")),
    ("NVSS", "VIII/65/nvss", "S1.4", ("S1.4",)),
    ("SUMSS", "VIII/81B/sumss212", "St", ("St", "Sp")),
]

GAIA_TAP_MIRRORS = (
    ("gea.esac.esa.int", "https://gea.esac.esa.int/tap-server/tap/sync", "gaiadr3.gaia_source"),
    ("gaia.ari.uni-heidelberg.de", "https://gaia.ari.uni-heidelberg.de/tap/sync", "gaiadr3.gaia_source"),
    ("dc.g-vo.org", "https://dc.g-vo.org/tap/sync", "gaia.dr3lite"),
)


@dataclass
class VetResult:
    results_dir: Path
    scan_key: str
    total_candidates: int
    n_alerts: int
    top_verdict: str
    vetted_csv: Path
    summary_md: Path
    online_status: str


def _parse_float(val: Any) -> float | None:
    try:
        if val is None or val == "" or np.ma.is_masked(val):
            return None
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _pick_vizier_mirror(timeout_s: int = 20) -> str:
    from astroquery.vizier import Vizier

    last_err: Exception | None = None
    for mirror in VIZIER_MIRRORS:
        try:
            v = Vizier(columns=["*", "+_r"], row_limit=10, timeout=timeout_s, vizier_server=mirror)
            v.query_region(
                SkyCoord(ra=0.0 * u.deg, dec=0.0 * u.deg),
                radius=1 * u.arcsec,
                catalog="VIII/65/nvss",
            )
            return mirror
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"All VizieR mirrors unreachable: {last_err}")


def _extract_coord(row: Any, colnames: list[str]) -> SkyCoord | None:
    ra_col = next((c for c in ("_RAJ2000", "RA_ICRS", "RAJ2000", "RAdeg", "ra", "RA") if c in colnames), None)
    de_col = next((c for c in ("_DEJ2000", "DE_ICRS", "DEJ2000", "DEdeg", "dec", "DE", "DEC") if c in colnames), None)
    if not ra_col or not de_col:
        return None
    ra_v, de_v = _parse_float(row[ra_col]), _parse_float(row[de_col])
    if ra_v is not None and de_v is not None:
        return SkyCoord(ra=ra_v * u.deg, dec=de_v * u.deg, frame="icrs")
    try:
        return SkyCoord(f"{row[ra_col]} {row[de_col]}", unit=(u.hourangle, u.deg), frame="icrs")
    except Exception:
        return None


def _query_radio_vizier(
    coords: SkyCoord,
    match_radius_arcsec: float = 15.0,
    bright_radius_arcmin: float = 15.0,
    bright_flux_mjy: float = 100.0,
    timeout_s: int = 25,
) -> tuple[dict[int, str], dict[int, str], str]:
    from astroquery.vizier import Vizier

    n = len(coords)
    radio_hits: dict[int, tuple[float, str]] = {}
    bright_hits: dict[int, tuple[float, str]] = {}

    mirror = _pick_vizier_mirror(timeout_s=timeout_s)
    v_match = Vizier(columns=["*", "+_r"], row_limit=200, timeout=timeout_s, vizier_server=mirror)

    # 1. Direct counterpart check (default 15" cone)
    for label, cat_id, _filt_col, flux_cols in RADIO_CATALOGS:
        try:
            tables = v_match.query_region(coords, radius=match_radius_arcsec * u.arcsec, catalog=cat_id)
        except Exception:
            continue
        if not tables:
            continue
        tbl = tables[0]
        cols = list(tbl.colnames)
        for row in tbl:
            q_idx = int(row["_q"]) - 1 if "_q" in cols else 0
            if not (0 <= q_idx < n):
                continue
            rc = _extract_coord(row, cols)
            if rc is None:
                continue
            sep = float(coords[q_idx].separation(rc).arcsec)
            if sep > match_radius_arcsec:
                continue
            flux = next(
                (_parse_float(row[fc]) for fc in flux_cols if fc in cols and _parse_float(row[fc]) is not None),
                None,
            )
            flux_str = f" {flux:.1f}mJy" if flux is not None else ""
            desc = f"{label} ({sep:.1f}\"{flux_str})"
            if q_idx not in radio_hits or sep < radio_hits[q_idx][0]:
                radio_hits[q_idx] = (sep, desc)

    # 2. Server-side flux-filtered bright-source sidelobe check (default 15' cone, >=100 mJy)
    for label, cat_id, filt_col, flux_cols in RADIO_CATALOGS:
        try:
            v_bright = Vizier(
                columns=["*", "+_r"],
                column_filters={filt_col: f">={bright_flux_mjy:g}"},
                row_limit=500,
                timeout=timeout_s,
                vizier_server=mirror,
            )
            tables = v_bright.query_region(coords, radius=bright_radius_arcmin * u.arcmin, catalog=cat_id)
        except Exception:
            continue
        if not tables:
            continue
        tbl = tables[0]
        cols = list(tbl.colnames)
        for row in tbl:
            q_idx = int(row["_q"]) - 1 if "_q" in cols else 0
            if not (0 <= q_idx < n):
                continue
            flux = next(
                (_parse_float(row[fc]) for fc in flux_cols if fc in cols and _parse_float(row[fc]) is not None),
                None,
            )
            if flux is None or flux < bright_flux_mjy:
                continue
            rc = _extract_coord(row, cols)
            if rc is None:
                continue
            sep_arcmin = float(coords[q_idx].separation(rc).arcmin)
            if sep_arcmin <= bright_radius_arcmin:
                desc = f"{label} {flux:.0f}mJy @ {sep_arcmin:.1f}'"
                if q_idx not in bright_hits or flux > bright_hits[q_idx][0]:
                    bright_hits[q_idx] = (flux, desc)

    return (
        {k: v_[1] for k, v_ in radio_hits.items()},
        {k: v_[1] for k, v_ in bright_hits.items()},
        mirror,
    )


def _query_gaia_vizier(
    coords: SkyCoord, radius_arcsec: float = 5.0, mirror: str | None = None, timeout_s: int = 25
) -> tuple[dict[int, str], str]:
    from astroquery.vizier import Vizier

    srv = mirror or _pick_vizier_mirror(timeout_s=timeout_s)
    v = Vizier(
        columns=["_RAJ2000", "_DEJ2000", "RA_ICRS", "DE_ICRS", "Source", "Gmag", "Plx"],
        row_limit=200, timeout=timeout_s, vizier_server=srv,
    )
    tables = v.query_region(coords, radius=radius_arcsec * u.arcsec, catalog="I/355/gaiadr3")
    best: dict[int, tuple[float, str]] = {}
    if tables:
        cols = list(tables[0].colnames)
        for row in tables[0]:
            qi = int(row["_q"]) - 1 if "_q" in cols else 0
            rc = _extract_coord(row, cols) if 0 <= qi < len(coords) else None
            sa = float(coords[qi].separation(rc).arcsec) if rc is not None else 999.0
            if sa <= radius_arcsec and (qi not in best or sa < best[qi][0]):
                gm = _parse_float(row["Gmag"]) if "Gmag" in cols else None
                plx = _parse_float(row["Plx"]) if "Plx" in cols else None
                ms = f" G={gm:.1f}" if gm is not None else ""
                ps = f" plx={plx:.1f}mas" if (plx is not None and plx > 1.0) else ""
                best[qi] = (sa, f"GaiaDR3 {str(row['Source']).strip()} ({sa:.1f}\"{ms}{ps})")
    return {k: v_[1] for k, v_ in best.items()}, f"VizieR:{srv}"


def _query_gaia_dr3(
    coords: SkyCoord, radius_arcsec: float = 5.0, timeout_s: int = 25, vizier_mirror: str | None = None
) -> tuple[dict[int, str], str]:
    try:
        return _query_gaia_vizier(coords, radius_arcsec=radius_arcsec, mirror=vizier_mirror, timeout_s=timeout_s)
    except Exception:
        pass
    import gzip, requests

    r_deg = radius_arcsec / 3600.0
    where = " OR ".join(
        f"DISTANCE(ra, dec, {c.ra.deg:.6f}, {c.dec.deg:.6f}) <= {r_deg:.6f}"
        for c in coords
    )
    rows, used, last_err = None, "", None
    for name, url, tbl in GAIA_TAP_MIRRORS:
        adql = f"SELECT source_id, ra, dec, phot_g_mean_mag, parallax FROM {tbl} WHERE {where}"
        try:
            resp = requests.post(
                url,
                data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql},
                timeout=timeout_s,
            )
            resp.raise_for_status()
            raw = gzip.decompress(resp.content) if resp.content[:2] == b"\x1f\x8b" else resp.content
            body = raw.decode("utf-8", errors="replace").lstrip()
            if body.startswith("<"):
                raise ValueError("Non-CSV response")
            rdr = csv.DictReader(io.StringIO(body))
            hdr = {h.strip().lower() for h in (rdr.fieldnames or [])}
            if not {"source_id", "ra", "dec"}.issubset(hdr):
                raise ValueError(f"Bad header: {sorted(hdr)[:4]}")
            rows = [{k.strip().lower(): v for k, v in r.items() if k} for r in rdr]
            used = name
            break
        except Exception as exc:
            last_err = exc
    if rows is None:
        raise RuntimeError(f"All Gaia mirrors failed: {last_err}")
    if not rows:
        return {}, used

    gc = SkyCoord(ra=[float(r["ra"]) for r in rows] * u.deg, dec=[float(r["dec"]) for r in rows] * u.deg, frame="icrs")
    idx, sep2d, _ = coords.match_to_catalog_sky(gc)
    hits: dict[int, str] = {}
    for i, (gi, sep) in enumerate(zip(idx, sep2d)):
        sa = float(sep.arcsec)
        if sa <= radius_arcsec:
            r = rows[int(gi)]
            gm, plx = _parse_float(r.get("phot_g_mean_mag")), _parse_float(r.get("parallax"))
            ms = f" G={gm:.1f}" if gm is not None else ""
            ps = f" plx={plx:.1f}mas" if (plx is not None and plx > 1.0) else ""
            hits[i] = f"GaiaDR3 {r['source_id']} ({sa:.1f}\"{ms}{ps})"
    return hits, used



def _query_simbad(
    coords: SkyCoord,
    radius_arcsec: float = 15.0,
    timeout_s: int = 20,
) -> tuple[dict[int, str], str]:
    import requests

    r_deg = radius_arcsec / 3600.0
    clauses = [
        f"1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {c.ra.deg:.6f}, {c.dec.deg:.6f}, {r_deg:.6f}))"
        for c in coords
    ]
    adql = (
        "SELECT main_id, otype, ra, dec FROM basic "
        "WHERE ra IS NOT NULL AND dec IS NOT NULL AND (" + " OR ".join(clauses) + ")"
    )

    last_err: Exception | None = None
    rows: list[dict[str, str]] | None = None
    used_mirror = ""
    for mirror_name, url in SIMBAD_TAP_MIRRORS:
        try:
            resp = requests.post(
                url,
                data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql},
                timeout=timeout_s,
            )
            resp.raise_for_status()
            rows = [{k.lower(): v for k, v in r.items()} for r in csv.DictReader(io.StringIO(resp.text))]
            used_mirror = mirror_name
            break
        except Exception as exc:
            last_err = exc

    if rows is None:
        raise RuntimeError(f"All SIMBAD TAP mirrors unreachable: {last_err}")
    if not rows:
        return {}, used_mirror

    valid_rows = [r for r in rows if _parse_float(r.get("ra")) is not None and _parse_float(r.get("dec")) is not None]
    if not valid_rows:
        return {}, used_mirror

    s_coords = SkyCoord(
        ra=[float(r["ra"]) for r in valid_rows] * u.deg,
        dec=[float(r["dec"]) for r in valid_rows] * u.deg,
        frame="icrs",
    )
    idx, sep2d, _ = coords.match_to_catalog_sky(s_coords)
    hits: dict[int, str] = {}
    for i, (si, sep) in enumerate(zip(idx, sep2d)):
        sep_as = float(sep.arcsec)
        if sep_as <= radius_arcsec:
            r = valid_rows[int(si)]
            main_id = (r.get("main_id") or "").strip()
            otype = (r.get("otype") or "").strip()
            otype_s = f" [{otype}]" if otype else ""
            hits[i] = f"{main_id}{otype_s} ({sep_as:.1f}\")"
    return hits, used_mirror


def _classify_row(
    chi2: float,
    min_chi2: float,
    flags: list[str],
    radio_match: str,
    gaia_match: str,
    simbad_match: str,
    burst_snr: float = 0.0,
    min_burst_snr: float = 7.5,
) -> str:
    if chi2 < min_chi2 and burst_snr < min_burst_snr:
        return "NOISE_FLOOR"
    if radio_match:
        return "KNOWN_RADIO_VAR"
    if "EDGE_ZONE" in flags:
        return "ARTIFACT_EDGE"
    if "CLUSTER_SPOKE" in flags:
        return "ARTIFACT_SPOKE"
    if "NEGATIVE_PEAK" in flags:
        return "ARTIFACT_NEGATIVE"
    if "EXTENDED_OR_SPOKE" in flags:
        return "ARTIFACT_EXTENDED"
    if gaia_match or simbad_match:
        return "STELLAR_OR_KNOWN"
    return "TRANSIENT_ALERT"


def vet_results_dir(
    results_dir: Path,
    telescope: str | None = None,
    online: bool = True,
    min_chi2: float | None = None,
    min_burst_snr: float | None = None,
    reject_negative_peak: bool | None = None,
    edge_warn_px: int = 384,
    cluster_radius_arcmin: float = 8.0,
    radio_radius_arcsec: float = 15.0,
    opt_radius_arcsec: float = 5.0,
    bright_radius_arcmin: float = 15.0,
    bright_flux_mjy: float = 100.0,
) -> VetResult:
    results_dir = results_dir.resolve()
    cand_csv = results_dir / "candidates.csv"
    if not cand_csv.exists():
        raise FileNotFoundError(f"candidates.csv not found in {results_dir}")

    parts = results_dir.parts
    if telescope is None:
        telescope = parts[-3] if len(parts) >= 3 and parts[-3] in ("askap", "meerkat", "vla", "lofar") else "askap"
    scan_key = f"SB{parts[-2]}_{parts[-1]}" if len(parts) >= 2 and parts[-2].isdigit() else results_dir.name

    prof = load_profile(telescope)
    ny = int(prof.stage1.get("ny", 3584))
    nx = int(prof.stage1.get("nx", 3584))
    cell_arcsec = float(prof.stage1.get("cell_arcsec", 2.0))
    chi2_thresh = float(min_chi2 if min_chi2 is not None else prof.stage2.get("min_chi2", 3.5))
    burst_thresh = float(min_burst_snr if min_burst_snr is not None else prof.stage2.get("min_burst_snr", 7.5))
    reject_neg = bool(
        reject_negative_peak
        if reject_negative_peak is not None
        else prof.stage2.get("reject_negative_peak", True)
    )

    with cand_csv.open("r", newline="") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        out_csv = results_dir / "vetted_candidates.csv"
        out_md = results_dir / "vet_summary.md"
        out_csv.write_text("")
        out_md.write_text(f"# Vetting Summary: {scan_key}\n\nNo candidates in `candidates.csv`.\n")
        return VetResult(results_dir, scan_key, 0, 0, "EMPTY", out_csv, out_md, "offline")

    coords = SkyCoord(
        ra=[float(r["ra_deg"]) for r in rows] * u.deg,
        dec=[float(r["dec_deg"]) for r in rows] * u.deg,
        frame="icrs",
    )
    sep_mat_arcmin = coords[:, None].separation(coords[None, :]).arcmin

    radio_matches: dict[int, str] = {}
    bright_nearby: dict[int, str] = {}
    gaia_matches: dict[int, str] = {}
    simbad_matches: dict[int, str] = {}
    status_parts: list[str] = []

    vizier_mirror: str | None = None
    if online:
        _ensure_ca_bundle()
        try:
            radio_matches, bright_nearby, mirror = _query_radio_vizier(
                coords,
                match_radius_arcsec=radio_radius_arcsec,
                bright_radius_arcmin=bright_radius_arcmin,
                bright_flux_mjy=bright_flux_mjy,
            )
            vizier_mirror = mirror
            status_parts.append(f"VizieR({mirror})")
        except Exception as exc:
            status_parts.append(f"VizieR(ERR:{type(exc).__name__})")
        try:
            gaia_matches, gm = _query_gaia_dr3(coords, radius_arcsec=opt_radius_arcsec, vizier_mirror=vizier_mirror)
            status_parts.append(f"GaiaDR3({gm})")
        except Exception as exc:
            status_parts.append(f"GaiaDR3(ERR:{type(exc).__name__})")
        try:
            simbad_matches, sb_mirror = _query_simbad(coords, radius_arcsec=radio_radius_arcsec)
            status_parts.append(f"SIMBAD({sb_mirror})")
        except Exception as exc:
            status_parts.append(f"SIMBAD(ERR:{type(exc).__name__})")
        online_status = ", ".join(status_parts)
    else:
        online_status = "offline"

    vetted_rows: list[dict[str, Any]] = []
    n_alerts = 0
    for i, r in enumerate(rows):
        y = int(float(r["y"]))
        x = int(float(r["x"]))
        chi2 = float(r["chi2"])
        burst_snr = float(r.get("burst_snr") or 0.0)
        raw_peak = r.get("peak_flux_mjy")
        peak_flux_mjy = float(raw_peak) if raw_peak not in (None, "") else 0.0
        raw_ssnr = r.get("stamp_snr")
        stamp_snr = float(raw_ssnr) if raw_ssnr not in (None, "") else None
        raw_ext = r.get("ring_ext_frac")
        ring_ext_frac = float(raw_ext) if raw_ext not in (None, "") else None
        raw_ray = r.get("max_ray_frac")
        max_ray_frac = float(raw_ray) if raw_ray not in (None, "") else None
        raw_coinc = r.get("coinc_bands")
        coinc_bands = int(float(raw_coinc)) if raw_coinc not in (None, "") else None
        bands_hit = int(float(r["bands_hit"]))

        edge_dist_px = min(x, nx - 1 - x, y, ny - 1 - y)
        radial_deg = math.hypot(x - nx / 2.0, y - ny / 2.0) * cell_arcsec / 3600.0
        cluster_n = int(np.sum(sep_mat_arcmin[i] <= cluster_radius_arcmin))

        flags: list[str] = []
        if chi2 < chi2_thresh:
            flags.append("LOW_CHI2")
        if burst_snr >= burst_thresh:
            flags.append("BURST_HIT")
        if reject_neg and peak_flux_mjy < 0.0:
            flags.append("NEGATIVE_PEAK")
        is_ray_spoke = max_ray_frac is not None and max_ray_frac >= 0.16
        if is_ray_spoke:
            flags.append("RAY_SPOKE")
        if (
            is_ray_spoke
            or (ring_ext_frac is not None and ring_ext_frac >= 0.03)
            or (stamp_snr is not None and burst_snr >= burst_thresh and stamp_snr < 4.0)
        ):
            flags.append("EXTENDED_OR_SPOKE")
        if edge_dist_px < edge_warn_px:
            flags.append("EDGE_ZONE")
        if cluster_n >= 3:
            flags.append("CLUSTER_SPOKE")
        if (coinc_bands >= 2) if coinc_bands is not None else (bands_hit >= 2):
            flags.append("MULTI_BAND")
        if i in bright_nearby:
            flags.append("NEAR_BRIGHT_RADIO")

        rm = radio_matches.get(i, "")
        bn = bright_nearby.get(i, "")
        gm = gaia_matches.get(i, "")
        sm = simbad_matches.get(i, "")
        verdict = _classify_row(chi2, chi2_thresh, flags, rm, gm, sm, burst_snr=burst_snr, min_burst_snr=burst_thresh)
        if verdict in ("TRANSIENT_ALERT", "STELLAR_OR_KNOWN"):
            n_alerts += 1

        enriched = dict(r)
        enriched.update(
            {
                "edge_dist_px": edge_dist_px,
                "radial_deg": f"{radial_deg:.3f}",
                "cluster_n": cluster_n,
                "flags": ";".join(flags),
                "radio_match": rm,
                "bright_nearby": bn,
                "gaia_match": gm,
                "simbad_match": sm,
                "verdict": verdict,
            }
        )
        vetted_rows.append(enriched)

    out_csv = results_dir / "vetted_candidates.csv"
    fieldnames = list(vetted_rows[0].keys())
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(vetted_rows)

    verdict_counts: dict[str, int] = {}
    for vr in vetted_rows:
        verdict_counts[vr["verdict"]] = verdict_counts.get(vr["verdict"], 0) + 1

    priority = (
        "TRANSIENT_ALERT",
        "STELLAR_OR_KNOWN",
        "KNOWN_RADIO_VAR",
        "ARTIFACT_SPOKE",
        "ARTIFACT_EDGE",
        "ARTIFACT_NEGATIVE",
        "ARTIFACT_EXTENDED",
        "NOISE_FLOOR",
    )
    top_verdict = next((p for p in priority if verdict_counts.get(p, 0) > 0), vetted_rows[0]["verdict"])

    has_burst = any("burst_snr" in vr for vr in vetted_rows)
    has_ray = has_burst and any("max_ray_frac" in vr for vr in vetted_rows)
    if has_ray:
        hdr_cols = "| Rank | Coord (ICRS) | Chi2 | BurstSNR | W(f) | Peak(mJy) | Coinc | Ray | Edge(px) | Clust | Verdict | Radio / Optical / SIMBAD Matches | Flags |"
        sep_cols = "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- | :--- |"
    elif has_burst:
        hdr_cols = "| Rank | Coord (ICRS) | Chi2 | BurstSNR | W(f) | Peak(mJy) | Hits | Edge(px) | Clust | Verdict | Radio / Optical / SIMBAD Matches | Flags |"
        sep_cols = "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- | :--- |"
    else:
        hdr_cols = "| Rank | Coord (ICRS) | Chi2 | Peak(mJy) | Hits | Edge(px) | Clust | Verdict | Radio / Optical / SIMBAD Matches | Flags |"
        sep_cols = "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- | :--- |"
    md_lines = [
        f"# OSTRICH Candidate Vetting Report — `{scan_key}`",
        "",
        f"- **Telescope profile:** `{telescope}` (`{nx}x{ny}`, `min_chi2={chi2_thresh:.2f}`, `min_burst_snr={burst_thresh:.1f}σ`, `reject_neg={reject_neg}`, `edge_warn_px={edge_warn_px}`)",
        f"- **Catalog queries:** `{online_status}`",
        f"- **High-priority alerts:** **{n_alerts}** / {len(vetted_rows)} candidates",
        "- **Verdict breakdown:** " + ", ".join(f"`{k}`={v}" for k, v in sorted(verdict_counts.items())),
        "",
        hdr_cols,
        sep_cols,
    ]
    for vr in vetted_rows:
        matches = " ; ".join(
            m for m in (vr["radio_match"], vr["gaia_match"], vr["simbad_match"], vr["bright_nearby"]) if m
        ) or "-"
        pk = float(vr.get("peak_flux_mjy") or 0.0)
        if has_ray:
            bs = float(vr.get("burst_snr") or 0.0)
            bw = int(float(vr.get("burst_width") or 0))
            cb = int(float(vr.get("coinc_bands") or 0))
            rf = float(vr.get("max_ray_frac") or 0.0)
            md_lines.append(
                f"| {vr['rank']} | `{vr['coord_icrs']}` | {float(vr['chi2']):.2f} | {bs:.1f}σ | {bw} | {pk:+.2f} | {cb} | {rf:.2f} | "
                f"{vr['edge_dist_px']} | {vr['cluster_n']} | **{vr['verdict']}** | {matches} | {vr['flags'] or '-'} |"
            )
        elif has_burst:
            bs = float(vr.get("burst_snr") or 0.0)
            bw = int(float(vr.get("burst_width") or 0))
            md_lines.append(
                f"| {vr['rank']} | `{vr['coord_icrs']}` | {float(vr['chi2']):.2f} | {bs:.1f}σ | {bw} | {pk:+.2f} | {vr['bands_hit']} | "
                f"{vr['edge_dist_px']} | {vr['cluster_n']} | **{vr['verdict']}** | {matches} | {vr['flags'] or '-'} |"
            )
        else:
            md_lines.append(
                f"| {vr['rank']} | `{vr['coord_icrs']}` | {float(vr['chi2']):.2f} | {pk:+.2f} | {vr['bands_hit']} | "
                f"{vr['edge_dist_px']} | {vr['cluster_n']} | **{vr['verdict']}** | {matches} | {vr['flags'] or '-'} |"
            )
    out_md = results_dir / "vet_summary.md"
    out_md.write_text("\n".join(md_lines) + "\n")

    return VetResult(
        results_dir=results_dir,
        scan_key=scan_key,
        total_candidates=len(vetted_rows),
        n_alerts=n_alerts,
        top_verdict=top_verdict,
        vetted_csv=out_csv,
        summary_md=out_md,
        online_status=online_status,
    )
