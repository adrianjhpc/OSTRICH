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

RADIO_CATALOGS: list[tuple[str, str, tuple[str, ...]]] = [
    ("RACS-low", "J/other/PASA/38.58/galcut", ("Ftot", "Fpeak", "Stot")),
    ("RACS-mid", "J/other/PASA/41.3", ("Ftot", "Fpeak", "Stot")),
    ("NVSS", "VIII/65/nvss", ("S1.4",)),
    ("SUMSS", "VIII/81B/sumss212", ("St", "Sp")),
]

ESA_GAIA_TAP_URL = "https://gea.esac.esa.int/tap-server/tap/sync"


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


def _pick_vizier(timeout_s: int = 20):
    from astroquery.vizier import Vizier

    last_err: Exception | None = None
    for mirror in VIZIER_MIRRORS:
        try:
            v = Vizier(columns=["*", "+_r"], row_limit=50, timeout=timeout_s, vizier_server=mirror)
            # Lightweight probe using NVSS on a single test coordinate
            v.query_region(
                SkyCoord(ra=0.0 * u.deg, dec=0.0 * u.deg),
                radius=1 * u.arcsec,
                catalog="VIII/65/nvss",
            )
            return v, mirror
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"All VizieR mirrors unreachable: {last_err}")


def _extract_coord(row: Any, colnames: list[str]) -> SkyCoord | None:
    ra_col = next((c for c in ("_RAJ2000", "RAJ2000", "RAdeg", "ra", "RA") if c in colnames), None)
    de_col = next((c for c in ("_DEJ2000", "DEJ2000", "DEdeg", "dec", "DE", "DEC") if c in colnames), None)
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
    bright_radius_arcmin: float = 5.0,
    bright_flux_mjy: float = 100.0,
) -> tuple[dict[int, str], dict[int, str], str]:
    n = len(coords)
    radio_hits: dict[int, tuple[float, str]] = {}
    bright_hits: dict[int, tuple[float, str]] = {}

    v, mirror = _pick_vizier()

    # 1. Direct counterpart check (15" cone) across RACS-low, RACS-mid, NVSS, SUMSS
    for label, cat_id, flux_cols in RADIO_CATALOGS:
        try:
            tables = v.query_region(coords, radius=match_radius_arcsec * u.arcsec, catalog=cat_id)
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
            flux = next((_parse_float(row[fc]) for fc in flux_cols if fc in cols and _parse_float(row[fc]) is not None), None)
            flux_str = f" {flux:.1f}mJy" if flux is not None else ""
            desc = f"{label} ({sep:.1f}\"{flux_str})"
            if q_idx not in radio_hits or sep < radio_hits[q_idx][0]:
                radio_hits[q_idx] = (sep, desc)

    # 2. Nearby bright continuum source check (5' cone, >100 mJy) for sidelobe attribution
    for label, cat_id, flux_cols in RADIO_CATALOGS[:3]:
        try:
            tables = v.query_region(coords, radius=bright_radius_arcmin * u.arcmin, catalog=cat_id)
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
            flux = next((_parse_float(row[fc]) for fc in flux_cols if fc in cols and _parse_float(row[fc]) is not None), None)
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


def _query_gaia_dr3(coords: SkyCoord, radius_arcsec: float = 5.0, timeout_s: int = 25) -> dict[int, str]:
    import requests

    r_deg = radius_arcsec / 3600.0
    clauses = [
        f"1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {c.ra.deg:.6f}, {c.dec.deg:.6f}, {r_deg:.6f}))"
        for c in coords
    ]
    adql = (
        "SELECT source_id, ra, dec, phot_g_mean_mag, parallax "
        "FROM gaiadr3.gaia_source WHERE " + " OR ".join(clauses)
    )
    resp = requests.post(
        ESA_GAIA_TAP_URL,
        data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql},
        timeout=timeout_s,
    )
    resp.raise_for_status()
    rows = list(csv.DictReader(io.StringIO(resp.text)))
    if not rows:
        return {}

    g_coords = SkyCoord(
        ra=[float(r["ra"]) for r in rows] * u.deg,
        dec=[float(r["dec"]) for r in rows] * u.deg,
        frame="icrs",
    )
    idx, sep2d, _ = coords.match_to_catalog_sky(g_coords)
    hits: dict[int, str] = {}
    for i, (gi, sep) in enumerate(zip(idx, sep2d)):
        sep_as = float(sep.arcsec)
        if sep_as <= radius_arcsec:
            r = rows[int(gi)]
            gmag = _parse_float(r.get("phot_g_mean_mag"))
            plx = _parse_float(r.get("parallax"))
            mag_s = f" G={gmag:.1f}" if gmag is not None else ""
            plx_s = f" plx={plx:.1f}mas" if (plx is not None and plx > 1.0) else ""
            hits[i] = f"GaiaDR3 {r['source_id']} ({sep_as:.1f}\"{mag_s}{plx_s})"
    return hits


def _query_simbad(coords: SkyCoord, radius_arcsec: float = 15.0, timeout_s: int = 15) -> dict[int, str]:
    from astroquery.simbad import Simbad

    sb = Simbad()
    sb.TIMEOUT = timeout_s
    try:
        sb.add_votable_fields("otype")
    except Exception:
        pass

    hits: dict[int, str] = {}
    for i, c in enumerate(coords):
        try:
            tbl = sb.query_region(c, radius=radius_arcsec * u.arcsec)
        except Exception:
            # Bail fast on first connection failure so we don't stall on all 15 rows
            if i == 0:
                raise
            break
        if tbl is None or len(tbl) == 0:
            continue
        cols = list(tbl.colnames)
        id_col = next((k for k in ("main_id", "MAIN_ID") if k in cols), cols[0])
        ot_col = next((k for k in ("otype", "OTYPE") if k in cols), None)
        row = tbl[0]
        rc = _extract_coord(row, cols)
        sep_s = f" {c.separation(rc).arcsec:.1f}\"" if rc is not None else ""
        otype_s = f" [{row[ot_col]}]" if ot_col and row[ot_col] else ""
        hits[i] = f"{str(row[id_col]).strip()}{otype_s}{sep_s}"
    return hits


def _classify_row(
    chi2: float,
    min_chi2: float,
    flags: list[str],
    radio_match: str,
    gaia_match: str,
    simbad_match: str,
) -> str:
    if chi2 < min_chi2:
        return "NOISE_FLOOR"
    if radio_match:
        return "KNOWN_RADIO_VAR"
    if "EDGE_ZONE" in flags:
        return "ARTIFACT_EDGE"
    if "CLUSTER_SPOKE" in flags:
        return "ARTIFACT_SPOKE"
    if gaia_match or simbad_match:
        return "STELLAR_OR_KNOWN"
    return "TRANSIENT_ALERT"


def vet_results_dir(
    results_dir: Path,
    telescope: str | None = None,
    online: bool = True,
    min_chi2: float | None = None,
    edge_warn_px: int = 384,
    cluster_radius_arcmin: float = 8.0,
    radio_radius_arcsec: float = 15.0,
    opt_radius_arcsec: float = 5.0,
) -> VetResult:
    results_dir = results_dir.resolve()
    cand_csv = results_dir / "candidates.csv"
    if not cand_csv.exists():
        raise FileNotFoundError(f"candidates.csv not found in {results_dir}")

    # Infer telescope & scan_key from scan_results/<tel>/<obs>/<sub_id> if not provided
    parts = results_dir.parts
    if telescope is None:
        telescope = parts[-3] if len(parts) >= 3 and parts[-3] in ("askap", "meerkat", "vla", "lofar") else "askap"
    scan_key = f"SB{parts[-2]}_{parts[-1]}" if len(parts) >= 2 and parts[-2].isdigit() else results_dir.name

    prof = load_profile(telescope)
    ny = int(prof.stage1.get("ny", 3584))
    nx = int(prof.stage1.get("nx", 3584))
    cell_arcsec = float(prof.stage1.get("cell_arcsec", 2.0))
    chi2_thresh = float(min_chi2 if min_chi2 is not None else prof.stage2.get("min_chi2", 3.5))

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

    # Pairwise angular separation matrix for cluster/spoke detection
    sep_mat_arcmin = coords[:, None].separation(coords[None, :]).arcmin

    radio_matches: dict[int, str] = {}
    bright_nearby: dict[int, str] = {}
    gaia_matches: dict[int, str] = {}
    simbad_matches: dict[int, str] = {}
    status_parts: list[str] = []

    if online:
        _ensure_ca_bundle()
        try:
            radio_matches, bright_nearby, mirror = _query_radio_vizier(
                coords, match_radius_arcsec=radio_radius_arcsec
            )
            status_parts.append(f"VizieR({mirror})")
        except Exception as exc:
            status_parts.append(f"VizieR(ERR:{type(exc).__name__})")
        try:
            gaia_matches = _query_gaia_dr3(coords, radius_arcsec=opt_radius_arcsec)
            status_parts.append("GaiaDR3(OK)")
        except Exception as exc:
            status_parts.append(f"GaiaDR3(ERR:{type(exc).__name__})")
        try:
            simbad_matches = _query_simbad(coords, radius_arcsec=radio_radius_arcsec)
            status_parts.append("SIMBAD(OK)")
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
        bands_hit = int(float(r["bands_hit"]))

        edge_dist_px = min(x, nx - 1 - x, y, ny - 1 - y)
        radial_deg = math.hypot(x - nx / 2.0, y - ny / 2.0) * cell_arcsec / 3600.0
        cluster_n = int(np.sum(sep_mat_arcmin[i] <= cluster_radius_arcmin))

        flags: list[str] = []
        if chi2 < chi2_thresh:
            flags.append("LOW_CHI2")
        if edge_dist_px < edge_warn_px:
            flags.append("EDGE_ZONE")
        if cluster_n >= 3:
            flags.append("CLUSTER_SPOKE")
        if bands_hit >= 2:
            flags.append("MULTI_BAND")
        if i in bright_nearby:
            flags.append("NEAR_BRIGHT_RADIO")

        rm = radio_matches.get(i, "")
        bn = bright_nearby.get(i, "")
        gm = gaia_matches.get(i, "")
        sm = simbad_matches.get(i, "")
        verdict = _classify_row(chi2, chi2_thresh, flags, rm, gm, sm)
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

    # Pick highest-priority verdict for ledger display
    priority = (
        "TRANSIENT_ALERT",
        "STELLAR_OR_KNOWN",
        "KNOWN_RADIO_VAR",
        "ARTIFACT_SPOKE",
        "ARTIFACT_EDGE",
        "NOISE_FLOOR",
    )
    top_verdict = next((p for p in priority if verdict_counts.get(p, 0) > 0), vetted_rows[0]["verdict"])

    md_lines = [
        f"# OSTRICH Candidate Vetting Report — `{scan_key}`",
        "",
        f"- **Telescope profile:** `{telescope}` (`{nx}x{ny}`, `min_chi2={chi2_thresh:.2f}`, `edge_warn_px={edge_warn_px}`)",
        f"- **Catalog queries:** `{online_status}`",
        f"- **High-priority alerts:** **{n_alerts}** / {len(vetted_rows)} candidates",
        "- **Verdict breakdown:** " + ", ".join(f"`{k}`={v}" for k, v in sorted(verdict_counts.items())),
        "",
        "| Rank | Coord (ICRS) | Chi2 | Hits | Edge(px) | Clust | Verdict | Radio / Optical / SIMBAD Matches | Flags |",
        "| ---: | :--- | ---: | ---: | ---: | ---: | :--- | :--- | :--- |",
    ]
    for vr in vetted_rows:
        matches = " ; ".join(m for m in (vr["radio_match"], vr["gaia_match"], vr["simbad_match"], vr["bright_nearby"]) if m) or "-"
        md_lines.append(
            f"| {vr['rank']} | `{vr['coord_icrs']}` | {float(vr['chi2']):.2f} | {vr['bands_hit']} | "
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
