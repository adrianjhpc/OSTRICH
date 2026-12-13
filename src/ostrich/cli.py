"""Unified CLI for OSTRICH multi-telescope object-storage transient discovery."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from ostrich import __version__
from ostrich.archives import ObservationRecord, get_archive_adapter
from ostrich.config import list_profiles, load_profile
from ostrich.ledger import connect, exec_retry, utc_now

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = REPO_ROOT / "scan_state.db"
DEFAULT_SCRATCH = Path("/newlust/adrianj/ostrich_scratch")
DEFAULT_RESULTS = REPO_ROOT / "scan_results"


def _submit_chain(
    rec: ObservationRecord,
    profile_name: str,
    input_path: Path,
    db_path: Path,
    work_dir: Path,
    results_dir: Path,
    nodes_s12: int,
    backend: str,
    cleanup_scratch: bool,
    cleanup_daos: bool,
    dry_run: bool = False,
) -> tuple[str, str]:
    s0_sh = REPO_ROOT / "slurm/run_scan_stage0.sh"
    s12_sh = REPO_ROOT / "slurm/run_scan_stage12.sh"
    log_dir = results_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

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
    if dry_run:
        print("[DRYRUN]", " ".join(cmd_s0))
        return "DRY_S0", "DRY_S12"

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
    if args.dry_run:
        for r in batch:
            print(f"[DRYRUN] Would download & scan {r.scan_key}: {r.filename}")
        return

    adapter.authenticate(username=args.user or os.environ.get("CASDA_USER"))
    backend = args.backend or prof.storage.get("default_backend", "raw-daos")
    nodes = args.nodes or int(prof.hpc.get("stage12_nodes", 8))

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
                r, prof.telescope, archive_path, args.db, work_dir, res_dir,
                nodes, backend, not args.keep_scratch, not args.keep_daos,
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
    print(f"\n{'Scan Key':<16} | {'Tel':<7} | {'Status':<15} | {'Cands':>5} | {'MaxChi2':>7} | {'E2E(s)':>6} | Top Candidate")
    print("-" * 96)
    for r in rows:
        nc = str(r["n_candidates"]) if r["n_candidates"] is not None else "-"
        mc = f"{r['max_chi2']:.2f}" if r["max_chi2"] is not None else "-"
        e2e = f"{r['e2e_wall_s']:.0f}" if r["e2e_wall_s"] is not None else "-"
        top = r["top_coord"] or (r["error_msg"][:26] if r["error_msg"] else "-")
        print(f"{r['scan_key']:<16} | {r['telescope']:<7} | {r['status']:<15} | {nc:>5} | {mc:>7} | {e2e:>6} | {top}")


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
    p_prof.add_argument("action", choices=["list", "show"])
    p_prof.add_argument("name", nargs="?", default="askap")
    p_prof.set_defaults(func=cmd_profile)

    for name, fn, help_txt in (
        ("query", cmd_query, "Query observatory archive for unscanned visibility datasets"),
        ("scan", cmd_scan, "Download observations and submit chained Slurm transient scans"),
    ):
        p = sub.add_parser(name, help=help_txt)
        p.add_argument("--telescope", default="askap", help="Telescope profile name (default: askap)")
        p.add_argument("--obs-id", nargs="+", help="Observation IDs / SBIDs")
        p.add_argument("--project", help="Project / survey collection filter")
        p.add_argument("--since", help="Minimum release date YYYY-MM-DD")
        p.add_argument("--coord", nargs=2, type=float, metavar=("RA_DEG", "DEC_DEG"))
        p.add_argument("--radius-deg", type=float, default=2.0)
        p.add_argument("--sub-id", nargs="+", help="Beam / sub-unit IDs")
        p.add_argument("--filename-like", default=None)
        p.add_argument("--include-unreleased", action="store_true")
        p.add_argument("--limit", type=int, default=200)
        if name == "scan":
            p.add_argument("--user", default=None, help="Archive username (or set CASDA_USER)")
            p.add_argument("--backend", default=None, help="Override storage backend (raw-daos, zarr-daos, zarr-s3, zarr-posix)")
            p.add_argument("--nodes", type=int, default=None, help="Override Stage 1+2 Slurm node count")
            p.add_argument("--scratch", type=Path, default=DEFAULT_SCRATCH)
            p.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
            p.add_argument("--max-inflight", type=int, default=3)
            p.add_argument("--max-new", type=int, default=None)
            p.add_argument("--keep-scratch", action="store_true")
            p.add_argument("--keep-daos", action="store_true")
            p.add_argument("--force", action="store_true")
            p.add_argument("--dry-run", action="store_true")
        p.set_defaults(func=fn)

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
