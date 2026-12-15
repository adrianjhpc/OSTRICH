#!/usr/bin/env python3
"""Parse multi-job contention waves into contend_raw.csv, contend_summary.md, and contend_comparison.png."""
from __future__ import annotations
import csv, re, statistics, sys
from collections import defaultdict
from pathlib import Path

HDR_RE = re.compile(r"\[CONTEND \] (.+)")
KV_RE = re.compile(r"(\w+)=([^\s]+)")
WAVE_RE = re.compile(r"\[CONTEND_WAVE\] wave=(\S+) backend=(\S+) k=(\d+) start_ts=([\d.]+) end_ts=([\d.]+) fail=(\d+)")
BEAM_RE = re.compile(r"\[CONTEND_BEAM\] wave=(\S+) beam=(\d+) hosts=\S+ start_ts=([\d.]+) end_ts=([\d.]+)")
PH_RE = re.compile(r"\[MICRO_SUMMARY\] phase=(\S+) backend=(\S+) ranks=(\d+) workers=(\d+).*?wall=([\d.]+)s \(([\d.]+) GiB, ([\d.]+) GiB/s\)")


def _overlap_pct(spans: list[tuple[float, float]]) -> float | None:
    if not spans: return None
    if len(spans) == 1: return 100.0
    t0, t1 = min(s[0] for s in spans), max(s[1] for s in spans)
    inter = max(0.0, min(s[1] for s in spans) - max(s[0] for s in spans))
    return round(100.0 * inter / max(t1 - t0, 1e-6), 1)


def parse_wave_dir(rd: Path) -> dict | None:
    wlogs = sorted(rd.glob("wave.*.out"))
    if not wlogs: return None
    wtext = "\n".join(p.read_text(errors="replace") for p in wlogs)
    mh = HDR_RE.search(wtext)
    if not mh: return None
    kv = dict(KV_RE.findall(mh.group(1)))
    k, be = int(kv["k"]), kv["backend"]
    row: dict = {
        "run": rd.name, "backend": be, "k": k, "npj": int(kv["npj"]),
        "total_nodes": int(kv["total_nodes"]), "n_time": int(kv["n_time"]),
        "shard": kv.get("shard", "0"), "stripe": int(kv.get("stripe", 1)),
    }
    for m in WAVE_RE.finditer(wtext):
        w, dt, fail = m.group(1), float(m.group(5)) - float(m.group(4)), int(m.group(6))
        row[f"{w}_wave_s"] = round(dt, 2); row[f"{w}_fail"] = fail

    spans: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for m in BEAM_RE.finditer(wtext):
        spans[m.group(1)].append((float(m.group(3)), float(m.group(4))))
    for w in ("write", "read", "cleanup"):
        if spans[w]: row[f"{w}_overlap_pct"] = _overlap_pct(spans[w])

    w_gibs, r_gibs, c_gibs, w_s, r_s, cube_gib = [], [], [], [], [], None
    for bf in sorted(rd.glob("beam*_*.out")):
        for m in PH_RE.finditer(bf.read_text(errors="replace")):
            ph, wall, gib, gibs = m.group(1), float(m.group(5)), float(m.group(6)), float(m.group(7))
            if ph == "write": cube_gib = gib; w_s.append(wall); w_gibs.append(gibs)
            elif ph == "read-tiles": cube_gib = cube_gib or gib; r_s.append(wall); r_gibs.append(gibs)
            elif ph == "cutouts": c_gibs.append(gibs)

    row["cube_gib"] = cube_gib
    if w_gibs and cube_gib:
        row["beam_write_gibs"] = round(statistics.median(w_gibs), 2)
        row["agg_write_gibs"] = round(k * cube_gib / max(max(w_s), 1e-6), 2)
        row["write_skew"] = round(max(w_s) / max(min(w_s), 1e-6), 2)
    if r_gibs and cube_gib:
        row["beam_read_gibs"] = round(statistics.median(r_gibs), 2)
        row["agg_read_gibs"] = round(k * cube_gib / max(max(r_s), 1e-6), 2)
        row["read_skew"] = round(max(r_s) / max(min(r_s), 1e-6), 2)
    if c_gibs: row["beam_cut_gibs"] = round(statistics.median(c_gibs), 2)
    if all(row.get(x) is not None for x in ("write_wave_s", "read_wave_s", "cleanup_wave_s")):
        row["cycle_s"] = round(row["write_wave_s"] + row["read_wave_s"] + row["cleanup_wave_s"], 1)
    return row


def med(vs):
    c = [v for v in vs if v is not None]
    return statistics.median(c) if c else None


def fmt(v, s=".2f"):
    return f"{v:{s}}" if v is not None else "-"


def plot_contend(agg: list[dict], out_png: Path, tag: str) -> None:
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    bes = list(dict.fromkeys(r["backend"] for r in agg))
    ks = sorted({r["k"] for r in agg})
    cols = {"raw-daos": "#1b9e77", "zarr-daos": "#386cb0", "zarr-lustre": "#d95f02"}
    fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.6))

    for be in bes:
        c = cols.get(be)
        pw = [(r["k"], r["agg_write_gibs"]) for r in agg if r["backend"] == be and r["agg_write_gibs"] is not None]
        pr = [(r["k"], r["agg_read_gibs"]) for r in agg if r["backend"] == be and r["agg_read_gibs"] is not None]
        if pw: ax[0].plot([p[0] for p in pw], [p[1] for p in pw], "o-", lw=2, color=c, label=f"{be} write")
        if pr: ax[0].plot([p[0] for p in pr], [p[1] for p in pr], "s--", lw=1.6, alpha=0.8, color=c, label=f"{be} read")
    ax[0].set_xticks(ks); ax[0].set_xlabel("Concurrent Beams (K)"); ax[0].set_ylabel("Aggregate Throughput (GiB/s)")
    ax[0].set_title("Aggregate Cluster Throughput"); ax[0].legend(fontsize=7.5); ax[0].grid(alpha=0.3)

    for be in bes:
        c = cols.get(be)
        pw = [(r["k"], r["w_ret_pct"]) for r in agg if r["backend"] == be and r["w_ret_pct"] is not None]
        pr = [(r["k"], r["r_ret_pct"]) for r in agg if r["backend"] == be and r["r_ret_pct"] is not None]
        if pw: ax[1].plot([p[0] for p in pw], [p[1] for p in pw], "o-", lw=2, color=c, label=f"{be} write")
        if pr: ax[1].plot([p[0] for p in pr], [p[1] for p in pr], "s--", lw=1.6, alpha=0.8, color=c, label=f"{be} read")
    ax[1].axhline(100, color="gray", ls=":", lw=1)
    ax[1].set_xticks(ks); ax[1].set_ylim(0, 115); ax[1].set_xlabel("Concurrent Beams (K)")
    ax[1].set_ylabel("Per-Beam Retention (% of K=1)"); ax[1].set_title("Contention Degradation (Higher = Better)")
    ax[1].legend(fontsize=7.5); ax[1].grid(alpha=0.3)

    max_k = max(ks)
    top = [r for r in agg if r["k"] == max_k]
    xs = list(range(len(top)))
    bw = [r["write_wave_s"] or 0 for r in top]
    br = [r["read_wave_s"] or 0 for r in top]
    bc = [r["cleanup_wave_s"] or 0 for r in top]
    ax[2].bar(xs, bw, label="Write Wave", color="#4e79a7")
    ax[2].bar(xs, br, bottom=bw, label="Read+Cut Wave", color="#f28e2b")
    ax[2].bar(xs, bc, bottom=[a + b for a, b in zip(bw, br)], label="Concurrent Teardown", color="#e15759")
    ax[2].set_xticks(xs); ax[2].set_xticklabels([r["backend"] for r in top], fontsize=9)
    ax[2].set_ylabel("Wave Wall Time (s)"); ax[2].set_title(f"K={max_k} Concurrent Survey Wave Cycle")
    ax[2].legend(fontsize=8); ax[2].grid(axis="y", alpha=0.3)

    fig.suptitle(f"OSTRICH Multi-Job Storage Contention — {tag}", fontsize=11, y=1.01)
    fig.tight_layout(); fig.savefig(out_png, dpi=150, bbox_inches="tight")
    print(f"[OK] Saved plot: {out_png}")


def main() -> None:
    cdir = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else sorted(Path("benchmarks/results").glob("contend_*"))[-1].resolve()
    rows = [r for d in sorted(cdir.iterdir()) if d.is_dir() and (r := parse_wave_dir(d))]
    if not rows:
        raise SystemExit(f"No contention logs found in {cdir}")
    cols = sorted({k for r in rows for k in r})
    with (cdir / "contend_raw.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)

    grp = defaultdict(list)
    for r in rows:
        grp[(r["k"], r["backend"])].append(r)
    agg = []
    for (k, be), g in sorted(grp.items()):
        agg.append({
            "k": k, "backend": be, "npj": g[0]["npj"], "nodes": g[0]["total_nodes"], "reps": len(g),
            "cube_gib": med([x.get("cube_gib") for x in g]),
            "beam_write_gibs": med([x.get("beam_write_gibs") for x in g]),
            "agg_write_gibs": med([x.get("agg_write_gibs") for x in g]),
            "write_skew": med([x.get("write_skew") for x in g]),
            "beam_read_gibs": med([x.get("beam_read_gibs") for x in g]),
            "agg_read_gibs": med([x.get("agg_read_gibs") for x in g]),
            "read_skew": med([x.get("read_skew") for x in g]),
            "beam_cut_gibs": med([x.get("beam_cut_gibs") for x in g]),
            "write_wave_s": med([x.get("write_wave_s") for x in g]),
            "read_wave_s": med([x.get("read_wave_s") for x in g]),
            "cleanup_wave_s": med([x.get("cleanup_wave_s") for x in g]),
            "cycle_s": med([x.get("cycle_s") for x in g]),
            "w_ov": med([x.get("write_overlap_pct") for x in g]),
            "r_ov": med([x.get("read_overlap_pct") for x in g]),
        })

    base = {r["backend"]: r for r in agg if r["k"] == min(x["k"] for x in agg)}
    for r in agg:
        b = base.get(r["backend"])
        r["w_ret_pct"] = round(100.0 * r["beam_write_gibs"] / b["beam_write_gibs"], 1) if b and r["beam_write_gibs"] and b["beam_write_gibs"] else None
        r["r_ret_pct"] = round(100.0 * r["beam_read_gibs"] / b["beam_read_gibs"], 1) if b and r["beam_read_gibs"] and b["beam_read_gibs"] else None

    md = [
        f"# OSTRICH Multi-Job Storage Contention — `{cdir.name}`", "",
        "| K (Nodes) | Backend | Beam W (GiB/s) | W Ret% | Agg W (GiB/s) | Beam R (GiB/s) | R Ret% | Agg R (GiB/s) | Cut (GiB/s) | W/R Skew | Teardown (s) | Wave Cycle (s) | Overlap W/R% |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: |",
    ]
    for r in agg:
        md.append(
            f"| {r['k']} ({r['nodes']}N) | `{r['backend']}` | {fmt(r['beam_write_gibs'])} | {fmt(r['w_ret_pct'], '.0f')}% | "
            f"{fmt(r['agg_write_gibs'])} | {fmt(r['beam_read_gibs'])} | {fmt(r['r_ret_pct'], '.0f')}% | "
            f"{fmt(r['agg_read_gibs'])} | {fmt(r['beam_cut_gibs'])} | {fmt(r['write_skew'], '.2f')}/{fmt(r['read_skew'], '.2f')} | "
            f"{fmt(r['cleanup_wave_s'], '.1f')} | {fmt(r['cycle_s'], '.1f')} | {fmt(r['w_ov'], '.0f')}/{fmt(r['r_ov'], '.0f')} |"
        )
    (cdir / "contend_summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    plot_contend(agg, cdir / "contend_comparison.png", cdir.name)


if __name__ == "__main__":
    main()
