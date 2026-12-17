"""Unified CLI for OSTRICH multi-telescope object-storage transient discovery."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from ostrich import __version__
from ostrich.archives import ObservationRecord, get_archive_adapter
from ostrich.config import TelescopeProfile, list_profiles, load_profile, profile_shell_exports
from ostrich.ledger import connect, exec_retry, update_scan, update_vet_stats, utc_now

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = REPO_ROOT / "scan_state.db"
DEFAULT_SCRATCH = Path("/newlust/adrianj/ostrich_scratch")
DEFAULT_RESULTS = REPO_ROOT / "scan_results"


def _resolve_wsclean_sif(prof: TelescopeProfile, override: Path | None) -> Path:
    if override is not None:
        return override.expanduser().resolve()
    raw = str(prof.stage0.get("container") or "containers/wsclean.sif")
    p = Path(os.path.expandvars(raw)).expanduser()
    return p if p.is_absolute() else (REPO_ROOT / p)


def _submit_chain(
    rec: ObservationRecord,
    profile_name: str,
    input_path: Path,
    db_path: Path,
    work_dir: Path,
    results_dir: Path,
    wsclean_sif: Path,
    nodes_s12: int,
    backend: str,
    run_askap_fix: bool,
    cleanup_scratch: bool,
    cleanup_daos: bool,
    dry_run: bool = False,
) -> tuple[str, str]:
    s0_sh = REPO_ROOT / "slurm/run_scan_stage0.sh"
    s12_sh = REPO_ROOT / "slurm/run_scan_stage12.sh"
    log_dir = results_dir / "logs"

    env_str = (
        f"ALL,"
        f"OSTRICH_HOME={REPO_ROOT},"
        f"OSTRICH_PROFILE={profile_name},"
        f"OSTRICH_BACKEND={backend},"
        f"SCAN_KEY={rec.scan_key},"
        f"SBID={rec.obs_id},"
        f"BEAM={rec.sub_id},"
        f"INPUT_PATH={input_path},"
        f"WORK_DIR={work_dir},"
        f"RESULTS_DIR={results_dir},"
        f"SCAN_DB={db_path},"
        f"WSCLEAN_SIF={wsclean_sif},"
        f"RUN_ASKAP_FIX={1 if run_askap_fix else 0},"
        f"CLEANUP_SCRATCH={1 if cleanup_scratch else 0},"
        f"CLEANUP_DAOS={1 if cleanup_daos else 0}"
    )

    cmd_s0 = [
        "sbatch", "--parsable", "--nodes=1",
        "--job-name", f"ostrich_s0_{rec.scan_key}",
        "--output", str(log_dir / f"stage0_{rec.scan_key}.%j.out"),
        "--export", env_str,
        str(s0_sh),
    ]
    cmd_s12_preview = [
        "sbatch", "--parsable", f"--nodes={nodes_s12}",
        "--dependency=afterok:<S0_JOB_ID>",
        "--job-name", f"ostrich_s12_{rec.scan_key}",
        "--output", str(log_dir / f"stage12_{rec.scan_key}.%j.out"),
        "--export", env_str,
        str(s12_sh),
    ]
    if dry_run:
        print("[DRYRUN] Stage 0  :", " ".join(cmd_s0))
        print("[DRYRUN] Stage 1+2:", " ".join(cmd_s12_preview))
        return "DRY_S0", "DRY_S12"

    log_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    jid_s0 = subprocess.check_output(cmd_s0, text=True).strip().split(";")[0]
    cmd_s12 = [
        "sbatch", "--parsable", f"--nodes={nodes_s12}",
        f"--dependency=afterok:{jid_s0}",
        "--job-name", f"ostrich_s12_{rec.scan_key}",
        "--output", str(log_dir / f"stage12_{rec.scan_key}.%j.out"),
        "--export", env_str,
        str(s12_sh),
    ]
    jid_s12 = subprocess.check_output(cmd_s12, text=True).strip().split(";")[0]
    return jid_s0, jid_s12


def cmd_profile(args: argparse.Namespace) -> None:
    if args.action == "list":
        print("Available telescope profiles:", ", ".join(list_profiles()))
    elif args.action == "env":
        print(profile_shell_exports(load_profile(args.name)))
    else:
        prof = load_profile(args.name)
        print(json.dumps(prof.__dict__, indent=2))


def cmd_query(args: argparse.Namespace) -> None:
    prof = load_profile(args.telescope)
    adapter = get_archive_adapter(prof.archive.get("adapter", "casda"))
    coord = tuple(args.coord) if args.coord else None
    recs = adapter.query(
        obs_ids=args.obs_id,
        project=args.project,
        since=args.since,
        coord=coord,
        radius_deg=args.radius_deg,
        sub_ids=args.sub_id,
        filename_like=args.filename_like or prof.archive.get("filename_like"),
        include_unreleased=args.include_unreleased,
        limit=args.limit,
    )
    if not recs:
        print("No matching observations found.")
        return

    existing = {}
    if args.db.exists():
        conn = connect(args.db)
        existing = {r["scan_key"]: r["status"] for r in conn.execute("SELECT scan_key, status FROM scans")}
        conn.close()

    print(f"\nFound {len(recs)} {prof.telescope.upper()} observations:")
    print(f"{'Scan Key':<16} | {'Collection':<14} | {'Released':<10} | {'State':<12} | Filename")
    print("-" * 112)
    for r in recs:
        st = existing.get(r.scan_key, "NEW")
        print(f"{r.scan_key:<16} | {r.project[:14]:<14} | {(r.release_date or '-'):<10} | {st:<12} | {r.filename}")


def cmd_scan(args: argparse.Namespace) -> None:
    prof = load_profile(args.telescope)
    adapter = get_archive_adapter(prof.archive.get("adapter", "casda"))
    coord = tuple(args.coord) if args.coord else None
    recs = adapter.query(
        obs_ids=args.obs_id,
        project=args.project,
        since=args.since,
        coord=coord,
        radius_deg=args.radius_deg,
        sub_ids=args.sub_id,
        filename_like=args.filename_like or prof.archive.get("filename_like"),
        include_unreleased=args.include_unreleased,
        limit=args.limit,
    )
    if not recs:
        print("No matching observations found.")
        return

    conn = connect(args.db)
    db_rows = {r["scan_key"]: dict(r) for r in conn.execute("SELECT * FROM scans")}
    active = sum(
        1 for r in db_rows.values()
        if r["status"] in ("DOWNLOADING", "QUEUED", "STAGE0_RUNNING", "STAGE0_DONE", "STAGE12_RUNNING")
    )
    conn.close()

    pending = [
        r for r in recs
        if args.force or r.scan_key not in db_rows or db_rows[r.scan_key]["status"] == "FAILED"
    ]
    if not pending:
        print("All matching datasets are already scanned or in progress (pass --force to re-run).")
        return

    slots = max(0, args.max_inflight - active)
    if args.max_new is not None:
        slots = min(slots, args.max_new)
    if slots == 0:
        print(f"In-flight cap reached ({active}/{args.max_inflight}).")
        return

    batch = pending[:slots]
    backend = args.backend or prof.storage.get("default_backend", "raw-daos")
    nodes = args.nodes or int(prof.hpc.get("stage12_nodes", 8))
    wsclean_sif = _resolve_wsclean_sif(prof, args.wsclean_sif)
    run_askap_fix = (
        args.fix_askap
        if args.fix_askap is not None
        else ("askapsoft_rescale" in prof.stage0.get("pre_hooks", []))
    )

    if args.dry_run:
        for r in batch:
            print(f"[DRYRUN] Would download & scan {r.scan_key}: {r.filename} ({nodes}N, {backend}, fix={run_askap_fix})")
        return

    adapter.authenticate(username=args.user or os.environ.get("CASDA_USER"))

    for r in batch:
        work_dir = args.scratch / r.telescope / r.obs_id / r.sub_id
        res_dir = args.results / r.telescope / r.obs_id / r.sub_id
        now = utc_now()
        exec_retry(
            args.db,
            lambda c: c.execute(
                """
                INSERT INTO scans (scan_key, telescope, obs_id, sub_id, project, filename, access_url, status, results_dir, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 'DOWNLOADING', ?, ?, ?)
                ON CONFLICT(scan_key) DO UPDATE SET status='DOWNLOADING', error_msg=NULL, updated_at=excluded.updated_at
                """,
                (r.scan_key, r.telescope, r.obs_id, r.sub_id, r.project, r.filename, r.access_url, str(res_dir), now, now),
            ),
        )
        try:
            archive_path = adapter.stage_and_download(r, dest_dir=work_dir, verify_checksum=True)
            j0, j12 = _submit_chain(
                rec=r,
                profile_name=prof.telescope,
                input_path=archive_path,
                db_path=args.db,
                work_dir=work_dir,
                results_dir=res_dir,
                wsclean_sif=wsclean_sif,
                nodes_s12=nodes,
                backend=backend,
                run_askap_fix=run_askap_fix,
                cleanup_scratch=not args.keep_scratch,
                cleanup_daos=not args.keep_daos,
            )
            exec_retry(
                args.db,
                lambda c: c.execute(
                    "UPDATE scans SET status='QUEUED', s0_job_id=?, s12_job_id=?, ms_path=?, updated_at=? WHERE scan_key=?",
                    (j0, j12, str(archive_path), utc_now(), r.scan_key),
                ),
            )
            print(f"[SUBMIT] {r.scan_key} -> S0={j0} -> S12={j12} ({nodes}N, {backend})")
        except Exception as exc:
            exec_retry(
                args.db,
                lambda c: c.execute(
                    "UPDATE scans SET status='FAILED', error_msg=?, updated_at=? WHERE scan_key=?",
                    (str(exc)[:500], utc_now(), r.scan_key),
                ),
            )
            print(f"[ERROR ] {r.scan_key}: {exc}")


def cmd_scan_local(args: argparse.Namespace) -> None:
    prof = load_profile(args.telescope)
    ms_path = args.ms.expanduser().resolve()
    if not ms_path.exists():
        raise SystemExit(f"Input path does not exist: {ms_path}")

    local_adapter = get_archive_adapter("local")
    obs_id, sub_id = local_adapter.extract_keys(args.obs_id or "", ms_path.name)
    if args.obs_id:
        obs_id = re.sub(r"^SB", "", args.obs_id, flags=re.IGNORECASE)
    if args.sub_id is not None:
        sub_id = f"beam{int(args.sub_id):02d}" if args.sub_id.isdigit() else args.sub_id

    scan_key = f"SB{obs_id}_{sub_id}" if obs_id.isdigit() else f"{obs_id}_{sub_id}"
    rec = ObservationRecord(
        scan_key=scan_key,
        obs_id=obs_id,
        sub_id=sub_id,
        telescope=prof.telescope,
        project="LOCAL",
        filename=ms_path.name,
        access_url=str(ms_path),
    )

    work_dir = args.scratch / prof.telescope / obs_id / sub_id
    res_dir = args.results / prof.telescope / obs_id / sub_id
    backend = args.backend or prof.storage.get("default_backend", "raw-daos")
    nodes = args.nodes or int(prof.hpc.get("stage12_nodes", 8))
    wsclean_sif = _resolve_wsclean_sif(prof, args.wsclean_sif)

    j0, j12 = _submit_chain(
        rec=rec,
        profile_name=prof.telescope,
        input_path=ms_path,
        db_path=args.db,
        work_dir=work_dir,
        results_dir=res_dir,
        wsclean_sif=wsclean_sif,
        nodes_s12=nodes,
        backend=backend,
        run_askap_fix=bool(args.fix_askap),
        cleanup_scratch=not args.keep_scratch,
        cleanup_daos=not args.keep_daos,
        dry_run=args.dry_run,
    )
    if args.dry_run:
        return

    now = utc_now()
    exec_retry(
        args.db,
        lambda c: c.execute(
            """
            INSERT INTO scans (scan_key, telescope, obs_id, sub_id, project, filename, access_url, status, s0_job_id, s12_job_id, ms_path, results_dir, created_at, updated_at)
            VALUES (?, ?, ?, ?, 'LOCAL', ?, ?, 'QUEUED', ?, ?, ?, ?, ?, ?)
            ON CONFLICT(scan_key) DO UPDATE SET
                status='QUEUED', s0_job_id=excluded.s0_job_id, s12_job_id=excluded.s12_job_id,
                ms_path=excluded.ms_path, results_dir=excluded.results_dir, error_msg=NULL, updated_at=excluded.updated_at
            """,
            (scan_key, prof.telescope, obs_id, sub_id, ms_path.name, str(ms_path), j0, j12, str(ms_path), str(res_dir), now, now),
        ),
    )
    print(f"[SUBMIT] {scan_key} (local) -> S0={j0} (1N) -> S12={j12} ({nodes}N, {backend})")


def cmd_update_state(args: argparse.Namespace) -> None:
    update_scan(
        db_path=args.db,
        scan_key=args.scan_key,
        status=args.status,
        ms_path=args.ms_path,
        n_time=args.n_time,
        s1_wall_s=args.s1_wall,
        s2_wall_s=args.s2_wall,
        e2e_wall_s=args.e2e_wall,
        candidates_csv=args.candidates_csv,
        error_msg=args.error,
    )


def cmd_status(args: argparse.Namespace) -> None:
    if not args.db.exists():
        print(f"No scan ledger found at {args.db}")
        return
    conn = connect(args.db)
    rows = conn.execute("SELECT * FROM scans ORDER BY updated_at DESC LIMIT ?", (args.limit,)).fetchall()
    conn.close()
    if not rows:
        print("Scan ledger is empty.")
        return
    print(
        f"\n{'Scan Key':<16} | {'Tel':<7} | {'Status':<15} | {'S0 Job':>8} | {'S12 Job':>8} | "
        f"{'Nt':>5} | {'Cands':>5} | {'Alerts':>6} | {'MaxChi2':>7} | {'E2E(s)':>6} | {'Verdict':<16} | Top Candidate"
    )
    print("-" * 148)
    for r in rows:
        nt = str(r["n_time"]) if r["n_time"] is not None else "-"
        nc = str(r["n_candidates"]) if r["n_candidates"] is not None else "-"
        na = str(r["n_alerts"]) if "n_alerts" in r.keys() and r["n_alerts"] is not None else "-"
        vd = (r["top_verdict"] or "-") if "top_verdict" in r.keys() else "-"
        mc = f"{r['max_chi2']:.2f}" if r["max_chi2"] is not None else "-"
        e2e = f"{r['e2e_wall_s']:.0f}" if r["e2e_wall_s"] is not None else "-"
        top = r["top_coord"] or (r["error_msg"][:26] if r["error_msg"] else "-")
        print(
            f"{r['scan_key']:<16} | {r['telescope']:<7} | {r['status']:<15} | "
            f"{(r['s0_job_id'] or '-'):>8} | {(r['s12_job_id'] or '-'):>8} | "
            f"{nt:>5} | {nc:>5} | {na:>6} | {mc:>7} | {e2e:>6} | {vd:<16} | {top}"
        )


def cmd_vet(args: argparse.Namespace) -> None:
    from ostrich.vet import vet_results_dir

    targets: list[Path] = []
    if args.results:
        targets.append(args.results.expanduser().resolve())
    elif args.all:
        root = args.results_root.expanduser().resolve()
        if root.exists():
            targets = sorted(c.parent for c in root.rglob("candidates.csv"))
    else:
        raise SystemExit("Pass --results <dir> or --all to vet candidates.")

    if not targets:
        print("No candidates.csv files found to vet.")
        return

    print(f"\n{'Scan Key':<16} | {'Cands':>5} | {'Alerts':>6} | {'Top Verdict':<17} | Catalog Status")
    print("-" * 92)
    for rdir in targets:
        res = vet_results_dir(
            results_dir=rdir,
            telescope=args.telescope,
            online=not args.offline,
            min_chi2=args.min_chi2,
            min_burst_snr=args.min_burst_snr,
            reject_negative_peak=not args.allow_negative,
            edge_warn_px=args.edge_warn_px,
            radio_radius_arcsec=args.radio_radius,
            opt_radius_arcsec=args.opt_radius,
            bright_radius_arcmin=args.bright_radius,
            bright_flux_mjy=args.bright_flux,
        )
        if args.db.exists():
            update_vet_stats(args.db, res.scan_key, res.n_alerts, res.top_verdict)
        print(
            f"{res.scan_key:<16} | {res.total_candidates:>5} | {res.n_alerts:>6} | "
            f"{res.top_verdict:<17} | {res.online_status}"
        )


def cmd_stage1(args: argparse.Namespace) -> None:
    from ostrich.stages import stage1_image
    sys.argv = ["ostrich image", *args.extra]
    stage1_image.main()


def cmd_stage2(args: argparse.Namespace) -> None:
    from ostrich.stages import stage2_search
    sys.argv = ["ostrich search", *args.extra]
    stage2_search.main()


def main() -> None:
    ap = argparse.ArgumentParser(prog="ostrich", description="Object-Storage Pipeline for Radio Event discoverY")
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_prof = sub.add_parser("profile", help="List or inspect telescope YAML profiles")
    p_prof.add_argument("action", choices=["list", "show", "env"])
    p_prof.add_argument("name", nargs="?", default="askap")
    p_prof.set_defaults(func=cmd_profile)

    for name, fn, help_txt in (
        ("query", cmd_query, "Query observatory archive for unscanned visibility datasets"),
        ("scan", cmd_scan, "Download observations and submit chained Slurm transient scans"),
    ):
        p = sub.add_parser(name, help=help_txt)
        p.add_argument("--telescope", default="askap", help="Telescope profile name (default: askap)")
        p.add_argument("--obs-id", "--sbid", dest="obs_id", nargs="+", help="Observation IDs / SBIDs")
        p.add_argument("--project", help="Project / survey collection filter")
        p.add_argument("--since", help="Minimum release date YYYY-MM-DD")
        p.add_argument("--coord", nargs=2, type=float, metavar=("RA_DEG", "DEC_DEG"))
        p.add_argument("--radius-deg", type=float, default=2.0)
        p.add_argument("--sub-id", "--beams", dest="sub_id", nargs="+", help="Beam / sub-unit IDs")
        p.add_argument("--filename-like", default=None)
        p.add_argument("--include-unreleased", action="store_true")
        p.add_argument("--limit", type=int, default=200)
        if name == "scan":
            p.add_argument("--user", "--opal-user", dest="user", default=None, help="Archive username (or set CASDA_USER)")
            p.add_argument("--backend", default=None, help="Override storage backend (raw-daos, zarr-daos, zarr-s3, zarr-posix)")
            p.add_argument("--nodes", type=int, default=None, help="Override Stage 1+2 Slurm node count")
            p.add_argument("--wsclean-sif", type=Path, default=None, help="Override WSClean Singularity image path")
            p.add_argument("--fix-askap", action=argparse.BooleanOptionalAction, default=None, help="Enable/disable askapsoft_rescale + fix_dir")
            p.add_argument("--scratch", type=Path, default=DEFAULT_SCRATCH)
            p.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
            p.add_argument("--max-inflight", type=int, default=3)
            p.add_argument("--max-new", type=int, default=None)
            p.add_argument("--keep-scratch", action="store_true")
            p.add_argument("--keep-daos", action="store_true")
            p.add_argument("--force", action="store_true")
            p.add_argument("--dry-run", action="store_true")
        p.set_defaults(func=fn)

    p_loc = sub.add_parser("scan-local", help="Submit an existing local .ms or .ms.tar through Stage 0 -> Stage 1+2")
    p_loc.add_argument("--ms", type=Path, required=True, help="Path to local .ms directory or .ms.tar archive")
    p_loc.add_argument("--telescope", default="askap", help="Telescope profile name (default: askap)")
    p_loc.add_argument("--obs-id", "--sbid", dest="obs_id", default=None, help="Override observation ID / SBID")
    p_loc.add_argument("--sub-id", "--beam", dest="sub_id", default=None, help="Override beam / sub-unit ID")
    p_loc.add_argument("--backend", default=None, help="Override storage backend (default: profile setting)")
    p_loc.add_argument("--nodes", type=int, default=None, help="Override Stage 1+2 Slurm node count")
    p_loc.add_argument("--wsclean-sif", type=Path, default=None, help="Override WSClean Singularity image path")
    p_loc.add_argument("--fix-askap", action="store_true", help="Run askapsoft_rescale + fix_dir before WSClean")
    p_loc.add_argument("--scratch", type=Path, default=DEFAULT_SCRATCH)
    p_loc.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    p_loc.add_argument("--keep-scratch", action="store_true", help="Retain temporary Stage 0 scratch outputs")
    p_loc.add_argument("--keep-daos", action="store_true", help="Retain DAOS container after Stage 2")
    p_loc.add_argument("--dry-run", action="store_true", help="Print sbatch commands without submitting")
    p_loc.set_defaults(func=cmd_scan_local)

    p_upd = sub.add_parser("update-state", help="Internal: update SQLite scan ledger from Slurm jobs")
    p_upd.add_argument("--scan-key", required=True)
    p_upd.add_argument("--status", required=True)
    p_upd.add_argument("--ms-path", default=None)
    p_upd.add_argument("--n-time", type=int, default=None)
    p_upd.add_argument("--s1-wall", type=float, default=None)
    p_upd.add_argument("--s2-wall", type=float, default=None)
    p_upd.add_argument("--e2e-wall", type=float, default=None)
    p_upd.add_argument("--candidates-csv", type=Path, default=None)
    p_upd.add_argument("--error", default=None)
    p_upd.set_defaults(func=cmd_update_state)

    p_vet = sub.add_parser("vet", help="Triage candidates and cross-match against RACS, NVSS, SUMSS, Gaia DR3, and SIMBAD")
    p_vet.add_argument("--results", type=Path, default=None, help="Single beam results directory containing candidates.csv")
    p_vet.add_argument("--all", action="store_true", help="Vet all candidates.csv under --results-root")
    p_vet.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS)
    p_vet.add_argument("--telescope", default=None, help="Override telescope profile (auto-inferred from path)")
    p_vet.add_argument("--offline", action="store_true", help="Run fast local geometric/statistical triage only (no network)")
    p_vet.add_argument("--min-chi2", type=float, default=None, help="Override profile chi2 threshold")
    p_vet.add_argument("--min-burst-snr", type=float, default=None, help="Override detrended burst SNR threshold (default: 7.5)")
    p_vet.add_argument("--allow-negative", action="store_true", help="Allow strictly negative peak_flux_mjy < 0 candidates to trigger alerts (e.g. Stokes V)")
    p_vet.add_argument("--edge-warn-px", type=int, default=384, help="Border margin in pixels for EDGE_ZONE flag")
    p_vet.add_argument("--radio-radius", type=float, default=15.0, help="Radio catalog match radius in arcsec")
    p_vet.add_argument("--opt-radius", type=float, default=5.0, help="Gaia DR3 match radius in arcsec")
    p_vet.add_argument("--bright-radius", type=float, default=15.0, help="Bright radio sidelobe search radius in arcmin")
    p_vet.add_argument("--bright-flux", type=float, default=100.0, help="Bright radio sidelobe flux floor in mJy")
    p_vet.set_defaults(func=cmd_vet)

    p_st = sub.add_parser("status", help="Inspect SQLite scan ledger")
    p_st.add_argument("--limit", type=int, default=50)
    p_st.set_defaults(func=cmd_status)

    p_s1 = sub.add_parser("image", help="Run Stage 1 MPI snapshot imager directly")
    p_s1.add_argument("extra", nargs=argparse.REMAINDER)
    p_s1.set_defaults(func=cmd_stage1)

    p_s2 = sub.add_parser("search", help="Run Stage 2 MPI 4D transient search directly")
    p_s2.add_argument("extra", nargs=argparse.REMAINDER)
    p_s2.set_defaults(func=cmd_stage2)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
