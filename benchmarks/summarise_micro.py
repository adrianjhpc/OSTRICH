#!/usr/bin/env python3
"""Parse OSTRICH microbenchmark logs into micro_raw.csv, micro_summary.md, and micro_comparison.png.

Accepts one or more campaign directories (e.g. benchmarks/results/micro_full_*).
"""
from __future__ import annotations
import csv, re, statistics, sys
from collections import defaultdict
from pathlib import Path

HDR_RE = re.compile(r"\[MICRO \] (.+)")
KV_RE = re.compile(r"(\w+)=([^\s]+)")
PH_RE = re.compile(
    r"\[MICRO_SUMMARY\] phase=(\S+) backend=(\S+) ranks=(\d+) workers=(\d+).*?"
    r"wall=([\d.]+)s \(([\d.]+) GiB, ([\d.]+) GiB/s\)"
)
CLEAN_RE = re.compile(r"\[MICRO_CLEANUP\] backend=(\S+) teardown_s=([\d.]+)")
CACHE_RE = re.compile(r"\[MICRO_CACHE\] evicted (\d+) files(?:/node)? via \S+ in ([\d.]+)s")


def _config_tag(row: dict) -> str:
    be = row["backend"]
    if be == "raw-daos":
        oc = row.get("oclass", "S1")
        inf = row.get("inflight")
        return f"raw-daos ({oc},q={inf})" if inf else f"raw-daos ({oc})"
    if be == "zarr-lustre":
        parts = []
        if row.get("shard") == "1":
            parts.append("shard")
        parts.append(f"c{row.get('stripe', 1)}")
        if row.get("ssize"):
            parts.append(row["ssize"])
        if int(row.get("mdts", 1)) > 1:
            parts.append(f"m{row['mdts']}")
        if row.get("drop") == "0":
            parts.append("warm")
        return f"zarr-lustre ({','.join(parts)})"
    return be


def parse_dir(rd: Path) -> dict | None:
    logs = sorted(rd.glob("*.out"))
    if not logs:
        return None
    text = "\n".join(p.read_text(errors="replace") for p in logs)
    mh = HDR_RE.search(text)
    if not mh:
        return None
    kv = dict(KV_RE.findall(mh.group(1)))
    if "backend" not in kv or "nodes" not in kv:
        return None
    row: dict = {
        "campaign": rd.parent.name, "run": rd.name, "backend": kv["backend"],
        "nodes": int(kv["nodes"]), "n_time": int(kv.get("n_time", 0)),
        "stripe": int(kv.get("stripe", 1)), "ssize": kv.get("ssize", ""),
        "mdts": int(kv.get("mdts", 1)), "shard": kv.get("shard", "0"),
        "drop": kv.get("drop", ""), "oclass": kv.get("oclass", "S1"),
        "inflight": kv.get("inflight", ""),
    }
    row["config"] = _config_tag(row)
    for m in PH_RE.finditer(text):
        ph, wall, gib, gibs = m.group(1), float(m.group(5)), float(m.group(6)), float(m.group(7))
        if ph == "write":
            row.update(cube_gib=gib, write_s=wall, write_gibs=gibs)
        elif ph == "read-tiles":
            row.update(read_s=wall, read_gibs=gibs)
        elif ph == "cutouts":
            row.update(cut_gib=gib, cut_s=wall, cut_gibs=gibs)
    if (mc := CACHE_RE.search(text)):
        row.update(evict_files=int(mc.group(1)), evict_s=float(mc.group(2)))
    cleans = [float(m.group(2)) for m in CLEAN_RE.finditer(text)]
    if cleans:
        row["teardown_s"] = cleans[-1]
    parts = [row.get(k) for k in ("write_s", "read_s", "cut_s")]
    if all(v is not None for v in parts):
        row["total_io_s"] = round(sum(parts) + (row.get("teardown_s") or 0.0), 2)
    return row


def med(vs):
    c = [v for v in vs if v is not None]
    return statistics.median(c) if c else None


def fmt(v, s=".2f"):
    return f"{v:{s}}" if v is not None else "-"


def plot_micro(agg: list[dict], out_png: Path, title_suffix: str) -> None:
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    max_n = max(r["nodes"] for r in agg)
    top = [r for r in agg if r["nodes"] == max_n]
    labels = [r["config"] for r in top]
    xs = list(range(len(top)))
    fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # Panel 1: M1 Write & M2 Tile Read Throughput at max node count
    w = 0.36
    ax[0].bar([x - w / 2 for x in xs], [r["write_gibs"] or 0 for r in top], width=w, label="M1 Write", color="#1b9e77")
    ax[0].bar([x + w / 2 for x in xs], [r["read_gibs"] or 0 for r in top], width=w, label="M2 Tile Read", color="#386cb0")
    ax[0].set_xticks(xs); ax[0].set_xticklabels(labels, rotation=22, ha="right", fontsize=8)
    ax[0].set_ylabel("Throughput (GiB/s)"); ax[0].set_title(f"M1 Write & M2 Read ({max_n} Nodes)")
    ax[0].legend(fontsize=8); ax[0].grid(axis="y", alpha=0.3)

    # Panel 2: Stacked Wall-Time Breakdown (Write + Read + Cutouts + Teardown)
    b_w = [r["write_s"] or 0 for r in top]
    b_r = [r["read_s"] or 0 for r in top]
    b_c = [r["cut_s"] or 0 for r in top]
    b_t = [r["teardown_s"] or 0 for r in top]
    ax[1].bar(xs, b_w, label="M1 Write", color="#4e79a7")
    ax[1].bar(xs, b_r, bottom=b_w, label="M2 Read", color="#f28e2b")
    b_wr = [a + b for a, b in zip(b_w, b_r)]
    ax[1].bar(xs, b_c, bottom=b_wr, label="M3 Cutouts", color="#59a14f")
    b_wrc = [a + b for a, b in zip(b_wr, b_c)]
    ax[1].bar(xs, b_t, bottom=b_wrc, label="Teardown (rm/destroy)", color="#e15759")
    ax[1].set_xticks(xs); ax[1].set_xticklabels(labels, rotation=22, ha="right", fontsize=8)
    ax[1].set_ylabel("Wall Time (s)"); ax[1].set_title(f"End-to-End I/O + Teardown ({max_n} Nodes)")
    ax[1].legend(fontsize=8); ax[1].grid(axis="y", alpha=0.3)

    # Panel 3: Strong scaling if >1 node count, otherwise M3 Cutouts throughput comparison
    uniq_nodes = sorted({r["nodes"] for r in agg})
    if len(uniq_nodes) > 1:
        for cfg in dict.fromkeys(r["config"] for r in agg):
            pts = sorted((r["nodes"], r["write_gibs"]) for r in agg if r["config"] == cfg and r["write_gibs"] is not None)
            if pts:
                ax[2].plot([p[0] for p in pts], [p[1] for p in pts], "o-", lw=2, label=cfg)
        ax[2].set_xlabel("Nodes"); ax[2].set_ylabel("M1 Write (GiB/s)"); ax[2].set_title("Write Strong Scaling")
        ax[2].legend(fontsize=7.5); ax[2].grid(alpha=0.3)
    else:
        vals = [r["cut_gibs"] or 0 for r in top]
        bars = ax[2].bar(xs, vals, color="#7570b3", width=0.55)
        for b, v in zip(bars, vals):
            if v > 0:
                ax[2].text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
        ax[2].set_xticks(xs); ax[2].set_xticklabels(labels, rotation=22, ha="right", fontsize=8)
        ax[2].set_ylabel("Throughput (GiB/s)"); ax[2].set_title(f"M3 15x4D Cutouts ({max_n} Nodes)")
        ax[2].grid(axis="y", alpha=0.3)

    fig.suptitle(f"OSTRICH 4D I/O Microbenchmark — {title_suffix}", fontsize=11, y=1.01)
    fig.tight_layout(); fig.savefig(out_png, dpi=150, bbox_inches="tight")
    print(f"[OK] Saved plot: {out_png}")


def main() -> None:
    if len(sys.argv) > 1:
        cdirs = [Path(a).resolve() for a in sys.argv[1:]]
    else:
        cdirs = [sorted(Path("benchmarks/results").glob("micro_*"))[-1].resolve()]

    rows: list[dict] = []
    for cd in cdirs:
        if cd.is_dir():
            for d in sorted(cd.iterdir()):
                if d.is_dir() and (r := parse_dir(d)):
                    rows.append(r)
    if not rows:
        raise SystemExit(f"No microbenchmark logs found in {[str(c) for c in cdirs]}")

    out_dir = cdirs[0] if len(cdirs) == 1 else cdirs[0].parent
    tag = cdirs[0].name if len(cdirs) == 1 else f"compare_{len(cdirs)}runs"
    cols = sorted({k for r in rows for k in r})
    with (out_dir / f"{tag}_raw.csv" if len(cdirs) > 1 else out_dir / "micro_raw.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)

    grp = defaultdict(list)
    for r in rows:
        grp[(r["nodes"], r["config"])].append(r)
    agg = [
        {
            "nodes": n, "config": cfg, "backend": g[0]["backend"], "reps": len(g),
            "cube_gib": med([x.get("cube_gib") for x in g]),
            "write_s": med([x.get("write_s") for x in g]), "write_gibs": med([x.get("write_gibs") for x in g]),
            "read_s": med([x.get("read_s") for x in g]), "read_gibs": med([x.get("read_gibs") for x in g]),
            "cut_s": med([x.get("cut_s") for x in g]), "cut_gibs": med([x.get("cut_gibs") for x in g]),
            "teardown_s": med([x.get("teardown_s") for x in g]),
            "total_io_s": med([x.get("total_io_s") for x in g]),
            "oclass": g[0]["oclass"], "mdts": g[0]["mdts"], "stripe": g[0]["stripe"], "shard": g[0]["shard"],
        }
        for (n, cfg), g in sorted(grp.items())
    ]

    md = [
        f"# OSTRICH Pure 4D I/O Microbenchmark — `{tag}`", "",
        "| Nodes | Config | Reps | Cube (GiB) | M1 Write (s) | M1 Write (GiB/s) | M2 Read (s) | M2 Read (GiB/s) | M3 Cutouts (s) | M3 Cutouts (GiB/s) | Teardown (s) | Total+Clean (s) |",
        "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in agg:
        md.append(
            f"| {r['nodes']} | `{r['config']}` | {r['reps']} | {fmt(r['cube_gib'])} | {fmt(r['write_s'], '.1f')} | "
            f"{fmt(r['write_gibs'])} | {fmt(r['read_s'], '.1f')} | {fmt(r['read_gibs'])} | {fmt(r['cut_s'], '.2f')} | "
            f"{fmt(r['cut_gibs'])} | {fmt(r['teardown_s'], '.1f')} | {fmt(r['total_io_s'], '.1f')} |"
        )
    out_md = out_dir / (f"{tag}_summary.md" if len(cdirs) > 1 else "micro_summary.md")
    out_png = out_dir / (f"{tag}_comparison.png" if len(cdirs) > 1 else "micro_comparison.png")
    out_md.write_text("\n".join(md) + "\n")
    print("\n".join(md))
    plot_micro(agg, out_png, tag)


if __name__ == "__main__":
    main()
