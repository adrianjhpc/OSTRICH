"""Multi-node-safe SQLite state ledger for transient scan orchestration."""
from __future__ import annotations

import csv
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=60.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=DELETE;")
    conn.execute("PRAGMA busy_timeout=60000;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS scans (
            scan_key TEXT PRIMARY KEY,
            telescope TEXT NOT NULL DEFAULT 'askap',
            obs_id TEXT NOT NULL,
            sub_id TEXT NOT NULL,
            project TEXT,
            filename TEXT,
            access_url TEXT,
            status TEXT NOT NULL,
            s0_job_id TEXT,
            s12_job_id TEXT,
            ms_path TEXT,
            results_dir TEXT,
            n_time INTEGER,
            n_candidates INTEGER,
            max_chi2 REAL,
            top_coord TEXT,
            s1_wall_s REAL,
            s2_wall_s REAL,
            e2e_wall_s REAL,
            error_msg TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    cols_existing = {r[1] for r in conn.execute("PRAGMA table_info(scans)").fetchall()}
    if "n_alerts" not in cols_existing:
        conn.execute("ALTER TABLE scans ADD COLUMN n_alerts INTEGER")
    if "top_verdict" not in cols_existing:
        conn.execute("ALTER TABLE scans ADD COLUMN top_verdict TEXT")
    conn.commit()
    return conn


def exec_retry(db_path: Path, fn) -> Any:
    for attempt in range(6):
        conn = connect(db_path)
        try:
            res = fn(conn)
            conn.commit()
            return res
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc).lower() or attempt == 5:
                raise
            time.sleep(0.5 * (attempt + 1))
        finally:
            conn.close()


def update_scan(
    db_path: Path,
    scan_key: str,
    status: str,
    ms_path: str | None = None,
    n_time: int | None = None,
    s1_wall_s: float | None = None,
    s2_wall_s: float | None = None,
    e2e_wall_s: float | None = None,
    candidates_csv: Path | None = None,
    error_msg: str | None = None,
) -> None:
    fields: dict[str, Any] = {"status": status, "updated_at": utc_now()}
    if ms_path is not None:
        fields["ms_path"] = ms_path
    if n_time is not None:
        fields["n_time"] = n_time
    if s1_wall_s is not None:
        fields["s1_wall_s"] = s1_wall_s
    if s2_wall_s is not None:
        fields["s2_wall_s"] = s2_wall_s
    if e2e_wall_s is not None:
        fields["e2e_wall_s"] = e2e_wall_s
    if error_msg is not None:
        fields["error_msg"] = error_msg[:500]
    if candidates_csv and candidates_csv.exists():
        with candidates_csv.open("r", newline="") as f:
            cands = list(csv.DictReader(f))
        fields["n_candidates"] = len(cands)
        if cands:
            fields["max_chi2"] = max(float(c["chi2"]) for c in cands)
            fields["top_coord"] = cands[0]["coord_icrs"]

    cols = ", ".join(f"{k}=?" for k in fields)
    vals = list(fields.values()) + [scan_key]
    exec_retry(db_path, lambda c: c.execute(f"UPDATE scans SET {cols} WHERE scan_key=?", vals))


def update_vet_stats(db_path: Path, scan_key: str, n_alerts: int, top_verdict: str) -> None:
    exec_retry(
        db_path,
        lambda c: c.execute(
            "UPDATE scans SET n_alerts=?, top_verdict=?, updated_at=? WHERE scan_key=?",
            (int(n_alerts), str(top_verdict), utc_now(), scan_key),
        ),
    )
