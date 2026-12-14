#!/usr/bin/env python3
"""Parse OSTRICH benchmark logs into summary_raw.csv, summary.md, and bench_comparison.png."""
from __future__ import annotations
import csv, re, statistics, sys
from collections import defaultdict
from pathlib import Path

HDR_RE = re.compile(r"\[BENCH \] backend=(\S+).*?nodes=(\d+).*?n_time=(\d+).*?stripe=(\d+)")
S1_RE = re.compile(
    r"\[SUMMARY\] stage=ducc0-image.*?wall=([\d.]+)s \(([\d.]+) GiB, ([\d.]+) GiB/s eff\)"
    r".*?ms_sum=([\d.]+)s grid_sum=([\d.]+)s write_sum=([\d.]+)s"
    r".*?retries=(\d+).*?max_rss=([\d.]+) GiB/rank \(([\d.]+) GiB/node\)"
)
S2_IO_RE = re.compile(
    r"\[SUMMARY\] mode=io-only.*?open=([\d.]+)s \| io_wall=([\d.]+)s \(([\d.]+) GiB, ([\d.]+) GiB/s(?: eff)?\)"
    r".*?io_sum=([\d.]+)s \| retries=(\d+) \| max_rss=([\d.]+) GiB/rank \(([\d.]+) GiB/node\)"
)
S2_RE = re.compile(
    r"\[SUMMARY\] mode=full.*?open=([\d.]+)s \| search=([\d.]+)s \(([\d.]+) GiB, ([\d.]+) GiB/s(?: eff)?\)"
    r"(?: \| cuts=([\d.]+)s \(([\d.]+) GiB, ([\d.]+) GiB/s\))?"
    r".*?total=([\d.]+)s \| retries=(\d+) \| max_rss=([\d.]+) GiB/rank \(([\d.]+) GiB/node\)"
)


def parse_run_dir(rdir: Path) -> dict | None:
    logs = sorted(rdir.glob("*.out"))
    if not logs:
        return None
    text = "\n".join(p.read_text(errors="replace") for p in logs)
    mh = HDR_RE.search(text)
    if not mh:
        return None
    row = {
        "run": rdir.name, "backend": mh.group(1), "nodes": int(mh.group(2)),
        "n_time": int(mh.group(3)), "stripe": int(mh.group(4)),
    }
    if (m1 := S1_RE.search(text)):
        row.update(
            s1_wall_s=float(m1.group(1)), cube_gib=float(m1.group(2)), s1_eff_gibs=float(m1.group(3)),
            s1_ms_sum_s=float(m1.group(4)), s1_grid_sum_s=float(m1.group(5)),
            s1_write_sum_s=float(m1.group(6)), s1_retries=int(m1.group(7)), s1_rss_node_gib=float(m1.group(9)),
        )
    if (mi := S2_IO_RE.search(text)):
        row.update(io_open_s=float(mi.group(1)), io_read_s=float(mi.group(2)), io_cube_gib=float(mi.group(3)), io_gibs=float(mi.group(4)), io_retries=int(mi.group(6)))
    if (m2 := S2_RE.search(text)):
        row.update(
            s2_open_s=float(m2.group(1)), s2_search_s=float(m2.group(2)), s2_cube_gib=float(m2.group(3)), s2_search_gibs=float(m2.group(4)),
            s2_cuts_s=float(m2.group(5)) if m2.group(5) else None, s2_cuts_gibs=float(m2.group(7)) if m2.group(7) else None,
            s2_total_s=float(m2.group(8)), s2_retries=int(m2.group(9)), s2_rss_node_gib=float(m2.group(11)),
        )
    if "s1_wall_s" in row and "s2_total_s" in row:
        row["e2e_s"] = round(row["s1_wall_s"] + row["s2_total_s"], 2)
    return row


def med(vals):
    c = [v for v in vals if v is not None]
    return statistics.median(c) if c else None


def fmt(v, spec=".2f"):
    return f"{v:{spec}}" if v is not None else "-"


def plot_summary(agg: list[dict], out_png: Path) -> None:
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    backends = ["raw-daos", "zarr-daos", "zarr-posix"]
    colors = {"raw-daos": "#1b9e77", "zarr-daos": "#d95f02", "zarr-posix": "#7570b3"}
    max_n = max(r["nodes"] for r in agg)
    top = {r["backend"]: r for r in agg if r["nodes"] == max_n}
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.3))

    for i, be in enumerate(backends):
        r = top.get(be, {})
        vals = [r.get("s1_eff_gibs") or 0, r.get("io_gibs") or 0, r.get("s2_search_gibs") or 0]
        ax[0].bar([p + (i - 1) * 0.25 for p in (0, 1, 2)], vals, width=0.25, label=be, color=colors[be])
    ax[0].set_xticks((0, 1, 2)); ax[0].set_xticklabels(["S1 Write", "S2 IO-Only", "S2 Search"])
    ax[0].set_ylabel("Throughput (GiB/s)"); ax[0].set_title(f"Throughput ({max_n} Nodes)")
    ax[0].legend(fontsize=8); ax[0].grid(axis="y", alpha=0.3)

    for i, be in enumerate(backends):
        r = top.get(be, {})
        s1, s2, cut = r.get("s1_wall_s") or 0, r.get("s2_search_s") or 0, r.get("s2_cuts_s") or 0
        ax[1].bar(i, s1, color="#4e79a7", label="Stage 1" if i == 0 else "")
        ax[1].bar(i, s2, bottom=s1, color="#f28e2b", label="Stage 2 Search" if i == 0 else "")
        ax[1].bar(i, cut, bottom=s1 + s2, color="#e15759", label="15x4D Cutouts" if i == 0 else "")
    ax[1].set_xticks((0, 1, 2)); ax[1].set_xticklabels(backends)
    ax[1].set_ylabel("Wall Time (s)"); ax[1].set_title(f"E2E Breakdown ({max_n} Nodes)")
    ax[1].legend(fontsize=8); ax[1].grid(axis="y", alpha=0.3)

    for be in backends:
        pts = sorted((r["nodes"], r.get("io_gibs") or r.get("s2_search_gibs")) for r in agg if r["backend"] == be)
        pts = [(n, v) for n, v in pts if v is not None]
        if pts:
            ax[2].plot([p[0] for p in pts], [p[1] for p in pts], "o-", label=be, color=colors[be], lw=2)
    ax[2].set_xlabel("Nodes"); ax[2].set_ylabel("Read Throughput (GiB/s)"); ax[2].set_title("Strong Scaling (Stage 2)")
    ax[2].legend(fontsize=8); ax[2].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out_png, dpi=150)
    print(f"[OK] Saved plot: {out_png}")


def main() -> None:
    cdir = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else sorted(Path("benchmarks/results").iterdir())[-1]
    rows = [r for d in sorted(cdir.iterdir()) if d.is_dir() and (r := parse_run_dir(d))]
    if not rows:
        raise SystemExit(f"No completed benchmark logs found under {cdir}")

    cols = sorted({k for r in rows for k in r})
    with (cdir / "summary_raw.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)

    groups = defaultdict(list)
    for r in rows:
        groups[(r["nodes"], r["backend"])].append(r)
    agg = [
        {
            "nodes": n, "backend": be, "reps": len(g), "cube_gib": med([x.get("cube_gib") for x in g]),
            "s1_wall_s": med([x.get("s1_wall_s") for x in g]), "s1_write_sum_s": med([x.get("s1_write_sum_s") for x in g]),
            "s1_eff_gibs": med([x.get("s1_eff_gibs") for x in g]), "io_gibs": med([x.get("io_gibs") for x in g]),
            "s2_search_s": med([x.get("s2_search_s") for x in g]), "s2_search_gibs": med([x.get("s2_search_gibs") for x in g]),
            "s2_cuts_s": med([x.get("s2_cuts_s") for x in g]), "s2_cuts_gibs": med([x.get("s2_cuts_gibs") for x in g]),
            "s2_total_s": med([x.get("s2_total_s") for x in g]), "e2e_s": med([x.get("e2e_s") for x in g]),
        }
        for (n, be), g in sorted(groups.items())
    ]
    posix_e2e = {r["nodes"]: r["e2e_s"] for r in agg if r["backend"] == "zarr-posix" and r["e2e_s"]}
    md = [
        f"# OSTRICH Storage Benchmark Summary — `{cdir.name}`", "",
        "| Nodes | Backend | Reps | Cube (GiB) | S1 Wall (s) | S1 WriteSum (s) | S2 IO-Only (GiB/s) | S2 Search (GiB/s) | Cutouts (GiB/s) | S2 Total (s) | E2E (s) | Speedup vs POSIX |",
        "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in agg:
        sp = (posix_e2e[r["nodes"]] / r["e2e_s"]) if (r["nodes"] in posix_e2e and r["e2e_s"]) else None
        md.append(
            f"| {r['nodes']} | `{r['backend']}` | {r['reps']} | {fmt(r['cube_gib'])} | {fmt(r['s1_wall_s'], '.1f')} | "
            f"{fmt(r['s1_write_sum_s'], '.1f')} | {fmt(r['io_gibs'])} | {fmt(r['s2_search_gibs'])} | {fmt(r['s2_cuts_gibs'])} | "
            f"{fmt(r['s2_total_s'], '.1f')} | {fmt(r['e2e_s'], '.1f')} | {fmt(sp, '.2f') + 'x' if sp else '-'} |"
        )
    (cdir / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    plot_summary(agg, cdir / "bench_comparison.png")


if __name__ == "__main__":
    main()
