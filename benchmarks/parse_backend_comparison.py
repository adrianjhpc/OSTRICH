#!/usr/bin/env python3
"""Parse 8-node backend comparison Slurm logs into a CSV and summary table."""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

BENCH_RE = re.compile(
    r"\[BENCH\s*\] backend=(?P<backend>\S+) nodes=(?P<nodes>\d+) job_id=(?P<job_id>\S+)"
)
S1_RE = re.compile(
    r"\[SUMMARY\] stage=ducc0-image backend=(?P<backend>\S+) "
    r"\(ranks=(?P<ranks>\d+), bw=(?P<bw>\d+), fw=(?P<fw>\d+), gt=(?P<gt>\d+)\) \| "
    r"wall=(?P<wall>[\d.]+)s \((?P<vol>[\d.]+) GiB, (?P<rate>[\d.]+) GiB/s eff\) \| "
    r"ms_sum=(?P<ms_sum>[\d.]+)s grid_sum=(?P<grid_sum>[\d.]+)s write_sum=(?P<write_sum>[\d.]+)s \| "
    r"retries=(?P<retries>\d+) \| max_rss=(?P<rss_rank>[\d.]+) GiB/rank \((?P<rss_node>[\d.]+) GiB/node\)"
)
S1_E2E_RE = re.compile(r"\[E2E\s+\] Stage 1 .*? wall:\s*(?P<s1_e2e>\d+)s")
BAND_RE = re.compile(r"\[BAND\s+\d+\] io_sum=(?P<io>[\d.]+)s \| filter_sum=(?P<flt>[\d.]+)s")
S2_RE = re.compile(
    r"\[SUMMARY\] mode=full backend=(?P<backend>\S+) "
    r"\(ranks=(?P<ranks>\d+), workers=(?P<workers>\d+)\) \| open=(?P<open>[\d.]+)s \| "
    r"search=(?P<search>[\d.]+)s \((?P<vol>[\d.]+) GiB, (?P<search_rate>[\d.]+) GiB/s eff\) \| "
    r"cuts=(?P<cuts>[\d.]+)s \((?P<cuts_vol>[\d.]+) GiB, (?P<cuts_rate>[\d.]+) GiB/s\) \| "
    r"(?:plots=(?P<plots>[\d.]+)s \| )?"
    r"total=(?P<total>[\d.]+)s \| retries=(?P<retries>\d+) \| "
    r"max_rss=(?P<rss_rank>[\d.]+) GiB/rank \((?P<rss_node>[\d.]+) GiB/node\)"
)
S2_E2E_RE = re.compile(
    r"\[E2E\s+\] Stage 2 .*? wall:\s*(?P<s2_e2e>\d+)s \| Total E2E:\s*(?P<total_e2e>\d+)s"
)
FNAME_JID_RE = re.compile(r"\.(\d+)\.out$")

ORDER = {"zarr-lustre": 0, "zarr-daos": 1, "raw-daos": 2}


def parse_log(path: Path) -> dict[str, object] | None:
    txt = path.read_text(errors="replace")
    m_s1 = S1_RE.search(txt)
    m_s2 = S2_RE.search(txt)
    if not (m_s1 and m_s2):
        return None

    m_bench = BENCH_RE.search(txt)
    m_s1_e2e = S1_E2E_RE.search(txt)
    m_s2_e2e = S2_E2E_RE.search(txt)
    m_jid = FNAME_JID_RE.search(path.name)

    backend = m_bench.group("backend") if m_bench else m_s1.group("backend")
    nodes = int(m_bench.group("nodes")) if m_bench else max(1, int(m_s1.group("ranks")) // 2)
    job_id = m_bench.group("job_id") if m_bench else (m_jid.group(1) if m_jid else path.stem)

    band_matches = list(BAND_RE.finditer(txt))
    s2_io_sum = sum(float(m.group("io")) for m in band_matches)
    s2_flt_sum = sum(float(m.group("flt")) for m in band_matches)

    s1_core = float(m_s1.group("wall"))
    s2_core = float(m_s2.group("total"))
    s1_e2e = float(m_s1_e2e.group("s1_e2e")) if m_s1_e2e else s1_core
    s2_e2e = float(m_s2_e2e.group("s2_e2e")) if m_s2_e2e else s2_core
    total_e2e = float(m_s2_e2e.group("total_e2e")) if m_s2_e2e else (s1_e2e + s2_e2e)
    vol_gib = float(m_s1.group("vol"))

    return {
        "backend": backend,
        "nodes": nodes,
        "cores": nodes * 48,
        "job_id": job_id,
        "s1_core_s": s1_core,
        "s1_e2e_s": s1_e2e,
        "s1_gib_s": float(m_s1.group("rate")),
        "s1_ms_sum_s": float(m_s1.group("ms_sum")),
        "s1_grid_sum_s": float(m_s1.group("grid_sum")),
        "s1_write_sum_s": float(m_s1.group("write_sum")),
        "s1_rss_node_gib": float(m_s1.group("rss_node")),
        "s2_open_s": float(m_s2.group("open")),
        "s2_io_sum_s": round(s2_io_sum, 1),
        "s2_filter_sum_s": round(s2_flt_sum, 1),
        "s2_search_s": float(m_s2.group("search")),
        "s2_search_gib_s": float(m_s2.group("search_rate")),
        "s2_cuts_s": float(m_s2.group("cuts")),
        "s2_cuts_gib_s": float(m_s2.group("cuts_rate")),
        "s2_plots_s": float(m_s2.group("plots")) if m_s2.group("plots") else 0.0,
        "s2_core_s": s2_core,
        "s2_e2e_s": s2_e2e,
        "s2_rss_node_gib": float(m_s2.group("rss_node")),
        "total_core_s": round(s1_core + s2_core, 3),
        "total_e2e_s": total_e2e,
        "e2e_eff_gib_s": round(vol_gib / total_e2e, 3),
        "retries": int(m_s1.group("retries")) + int(m_s2.group("retries")),
        "log_file": path.name,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Parse 8-node backend comparison logs into CSV.")
    ap.add_argument("log_dir", type=Path, help="Directory containing cmp_8n_*.out files")
    ap.add_argument("--csv", type=Path, default=Path("backend_comparison_8n.csv"), help="Output CSV path")
    ap.add_argument("--all", action="store_true", help="Keep all runs per backend (default: latest per backend)")
    args = ap.parse_args()

    logs = sorted(args.log_dir.glob("*.out"), key=lambda p: p.stat().st_mtime)
    parsed = []
    for lf in logs:
        rec = parse_log(lf)
        if rec is None:
            print(f"[SKIP  ] Incomplete log: {lf.name}")
        else:
            parsed.append(rec)

    if not parsed:
        raise SystemExit(f"No completed backend comparison logs found in {args.log_dir}")

    if not args.all:
        latest: dict[str, dict[str, object]] = {}
        for rec in parsed:
            latest[str(rec["backend"])] = rec
        rows = sorted(latest.values(), key=lambda r: (ORDER.get(str(r["backend"]), 99), str(r["backend"])))
    else:
        rows = sorted(parsed, key=lambda r: (ORDER.get(str(r["backend"]), 99), str(r["job_id"])))

    # Baseline for relative speedup: zarr-lustre if present, else slowest E2E
    base = next((r for r in rows if r["backend"] == "zarr-lustre"), max(rows, key=lambda r: float(r["total_e2e_s"])))
    base_name = str(base["backend"])

    for r in rows:
        r["s1_write_speedup"] = round(float(base["s1_write_sum_s"]) / max(float(r["s1_write_sum_s"]), 1e-6), 2)
        r["s2_search_speedup"] = round(float(base["s2_search_s"]) / float(r["s2_search_s"]), 2)
        r["s2_cuts_speedup"] = round(float(base["s2_cuts_s"]) / float(r["s2_cuts_s"]), 2)
        r["e2e_speedup"] = round(float(base["total_e2e_s"]) / float(r["total_e2e_s"]), 2)

    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(
        f"\n{'Backend':<12} | {'S1 Core':>8} | {'S1 WrSum':>8} | {'S2 Open':>7} | {'S2 Srch':>7} | "
        f"{'S2 GiB/s':>8} | {'Cuts':>6} | {'E2E':>6} | {f'vs {base_name}':>14} | {'S1/S2 RSS':>13}"
    )
    print("-" * 116)
    for r in rows:
        rss_pair = f"{r['s1_rss_node_gib']:.1f}/{r['s2_rss_node_gib']:.1f}G"
        print(
            f"{r['backend']:<12} | {r['s1_core_s']:7.1f}s | {r['s1_write_sum_s']:7.1f}s | "
            f"{r['s2_open_s']:6.2f}s | {r['s2_search_s']:6.1f}s | {r['s2_search_gib_s']:8.2f} | "
            f"{r['s2_cuts_s']:5.1f}s | {r['total_e2e_s']:5.0f}s | {r['e2e_speedup']:13.2f}x | {rss_pair:>13}"
        )
    print(f"\nWrote {len(rows)} rows to {args.csv}")


if __name__ == "__main__":
    main()
