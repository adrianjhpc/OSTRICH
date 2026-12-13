#!/usr/bin/env python3
"""Parse VASTER strong-scaling Slurm logs into a summary CSV and terminal table."""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

SCALE_RE = re.compile(
    r"\[SCALE\s*\] nodes=(?P<nodes>\d+) cores=(?P<cores>\d+) "
    r"s1_ranks=(?P<s1_ranks>\d+) s2_ranks=(?P<s2_ranks>\d+) job_id=(?P<job_id>\S+)"
)
S1_RE = re.compile(
    r"\[SUMMARY\] stage=ducc0-image backend=(?P<backend>\S+) "
    r"\(ranks=(?P<ranks>\d+), bw=(?P<bw>\d+), fw=(?P<fw>\d+), gt=(?P<gt>\d+)\) \| "
    r"wall=(?P<wall>[\d.]+)s \((?P<vol>[\d.]+) GiB, (?P<rate>[\d.]+) GiB/s eff\) \| "
    r"ms_sum=(?P<ms_sum>[\d.]+)s grid_sum=(?P<grid_sum>[\d.]+)s write_sum=(?P<write_sum>[\d.]+)s \| "
    r"retries=(?P<retries>\d+) \| max_rss=(?P<rss_rank>[\d.]+) GiB/rank \((?P<rss_node>[\d.]+) GiB/node\)"
)
S1_E2E_RE = re.compile(r"\[E2E\s+\] Stage 1 .*? wall:\s*(?P<s1_e2e>\d+)s")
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
FNAME_RE = re.compile(r"(\d+)n\.(\d+)\.out$")


def parse_log(path: Path) -> dict[str, object] | None:
    txt = path.read_text(errors="replace")
    m_s1 = S1_RE.search(txt)
    m_s2 = S2_RE.search(txt)
    if not (m_s1 and m_s2):
        return None

    m_sc = SCALE_RE.search(txt)
    m_s1_e2e = S1_E2E_RE.search(txt)
    m_s2_e2e = S2_E2E_RE.search(txt)
    m_fn = FNAME_RE.search(path.name)

    s1_ranks = int(m_s1.group("ranks"))
    nodes = int(m_sc.group("nodes")) if m_sc else (int(m_fn.group(1)) if m_fn else max(1, s1_ranks // 2))
    job_id = m_sc.group("job_id") if m_sc else (m_fn.group(2) if m_fn else path.stem)

    s1_core = float(m_s1.group("wall"))
    s2_core = float(m_s2.group("total"))
    s1_e2e = float(m_s1_e2e.group("s1_e2e")) if m_s1_e2e else s1_core
    s2_e2e = float(m_s2_e2e.group("s2_e2e")) if m_s2_e2e else s2_core
    total_e2e = float(m_s2_e2e.group("total_e2e")) if m_s2_e2e else (s1_e2e + s2_e2e)
    vol_gib = float(m_s1.group("vol"))

    return {
        "nodes": nodes,
        "cores": nodes * 48,
        "job_id": job_id,
        "backend": m_s1.group("backend"),
        "s1_ranks": s1_ranks,
        "s1_fw": int(m_s1.group("fw")),
        "s1_core_s": s1_core,
        "s1_e2e_s": s1_e2e,
        "s1_gib_s": float(m_s1.group("rate")),
        "s1_ms_sum_s": float(m_s1.group("ms_sum")),
        "s1_grid_sum_s": float(m_s1.group("grid_sum")),
        "s1_write_sum_s": float(m_s1.group("write_sum")),
        "s1_rss_rank_gib": float(m_s1.group("rss_rank")),
        "s1_rss_node_gib": float(m_s1.group("rss_node")),
        "s2_ranks": int(m_s2.group("ranks")),
        "s2_workers": int(m_s2.group("workers")),
        "s2_search_s": float(m_s2.group("search")),
        "s2_search_gib_s": float(m_s2.group("search_rate")),
        "s2_cuts_s": float(m_s2.group("cuts")),
        "s2_cuts_gib_s": float(m_s2.group("cuts_rate")),
        "s2_plots_s": float(m_s2.group("plots")) if m_s2.group("plots") else 0.0,
        "s2_core_s": s2_core,
        "s2_e2e_s": s2_e2e,
        "s2_rss_rank_gib": float(m_s2.group("rss_rank")),
        "s2_rss_node_gib": float(m_s2.group("rss_node")),
        "total_core_s": round(s1_core + s2_core, 3),
        "total_e2e_s": total_e2e,
        "e2e_eff_gib_s": round(vol_gib / total_e2e, 3),
        "retries": int(m_s1.group("retries")) + int(m_s2.group("retries")),
        "log_file": path.name,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Parse strong-scaling Slurm logs into CSV.")
    ap.add_argument("log_dir", type=Path, help="Directory containing scale_e2e_*n.*.out files")
    ap.add_argument("--csv", type=Path, default=Path("strong_scaling_summary.csv"), help="Output CSV path")
    ap.add_argument("--all", action="store_true", help="Keep all runs per node count (default: latest per node count)")
    args = ap.parse_args()

    logs = sorted(args.log_dir.glob("*.out"), key=lambda p: p.stat().st_mtime)
    parsed: list[dict[str, object]] = []
    for lf in logs:
        rec = parse_log(lf)
        if rec is None:
            print(f"[SKIP  ] Incomplete log: {lf.name}")
        else:
            parsed.append(rec)

    if not parsed:
        raise SystemExit(f"No completed scaling logs found in {args.log_dir}")

    if not args.all:
        latest: dict[int, dict[str, object]] = {}
        for rec in parsed:
            latest[int(rec["nodes"])] = rec
        rows = [latest[n] for n in sorted(latest)]
    else:
        rows = sorted(parsed, key=lambda r: (int(r["nodes"]), str(r["job_id"])))

    # Reference baseline: smallest node count present (ideally 1 node)
    base = rows[0]
    base_n = int(base["nodes"])
    base_s1 = float(base["s1_core_s"])
    base_s2 = float(base["s2_search_s"])
    base_e2e = float(base["total_e2e_s"])

    for r in rows:
        scale_factor = int(r["nodes"]) / base_n
        s1_sp = base_s1 / float(r["s1_core_s"])
        s2_sp = base_s2 / float(r["s2_search_s"])
        e2e_sp = base_e2e / float(r["total_e2e_s"])
        r["s1_speedup"] = round(s1_sp, 2)
        r["s1_eff_pct"] = round(100.0 * s1_sp / scale_factor, 1)
        r["s2_search_speedup"] = round(s2_sp, 2)
        r["s2_search_eff_pct"] = round(100.0 * s2_sp / scale_factor, 1)
        r["e2e_speedup"] = round(e2e_sp, 2)
        r["e2e_eff_pct"] = round(100.0 * e2e_sp / scale_factor, 1)

    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(
        f"\n{'Nodes':>5} | {'Cores':>5} | {'S1 Core':>8} | {'S1 GiB/s':>8} | {'S2 Srch':>7} | {'S2 GiB/s':>8} | "
        f"{'Cuts':>6} | {'Plots':>5} | {'E2E':>7} | {'Speedup':>7} | {'Eff%':>5} | {'S1/S2 RSS(node)':>15}"
    )
    print("-" * 116)
    for r in rows:
        rss_pair = f"{r['s1_rss_node_gib']:.1f} / {r['s2_rss_node_gib']:.1f}G"
        print(
            f"{r['nodes']:5d} | {r['cores']:5d} | {r['s1_core_s']:7.1f}s | {r['s1_gib_s']:8.2f} | "
            f"{r['s2_search_s']:6.1f}s | {r['s2_search_gib_s']:8.2f} | {r['s2_cuts_s']:5.1f}s | "
            f"{r['s2_plots_s']:4.1f}s | {r['total_e2e_s']:6.0f}s | {r['e2e_speedup']:6.2f}x | "
            f"{r['e2e_eff_pct']:5.1f} | {rss_pair:>15}"
        )
    print(f"\nWrote {len(rows)} rows to {args.csv}")


if __name__ == "__main__":
    main()
