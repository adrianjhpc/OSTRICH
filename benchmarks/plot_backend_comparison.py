#!/usr/bin/env python3
"""Generate publication-ready 8-node backend comparison figures from backend_comparison_8n.csv."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

# Colorblind-safe Okabe-Ito palette (matching plot_strong_scaling.py)
PALETTE = {
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "amber": "#E69F00",
    "sky": "#56B4E9",
    "slate": "#4D4D4D",
    "light_gray": "#B8B8B8",
}

BACKEND_ORDER = {"zarr-lustre": 0, "zarr-daos": 1, "raw-daos": 2}
BACKEND_LABELS = {
    "zarr-lustre": "zarr-lustre\n(Lustre 8-OST)",
    "zarr-daos": "zarr-daos\n(Zarr on DAOS)",
    "raw-daos": "raw-daos\n(Direct DAOS)",
}
BACKEND_COLORS = {
    "zarr-lustre": PALETTE["vermillion"],
    "zarr-daos": PALETTE["blue"],
    "raw-daos": PALETTE["green"],
}


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "legend.fontsize": 8.2,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#DDDDDD",
            "legend.framealpha": 0.92,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": "#D9D9D9",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.8,
            "axes.axisbelow": True,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.08,
        }
    )


def load_comparison(csv_path: Path) -> dict[str, object]:
    with csv_path.open("r", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"No data rows found in {csv_path}")

    rows.sort(key=lambda r: (BACKEND_ORDER.get(r["backend"], 99), r["backend"]))
    backends = [r["backend"] for r in rows]

    def _arr(col: str, default: float = 0.0) -> np.ndarray:
        return np.array([float(r.get(col, default) or default) for r in rows], dtype=float)

    d: dict[str, object] = {
        "backends": backends,
        "labels": [BACKEND_LABELS.get(b, b) for b in backends],
        "colors": [BACKEND_COLORS.get(b, PALETTE["slate"]) for b in backends],
        "nodes": int(rows[0].get("nodes", 8)),
        "cores": int(rows[0].get("cores", 384)),
        "s1_core_s": _arr("s1_core_s"),
        "s1_write_sum_s": _arr("s1_write_sum_s"),
        "s1_rss_node_gib": _arr("s1_rss_node_gib"),
        "s2_search_s": _arr("s2_search_s"),
        "s2_search_gib_s": _arr("s2_search_gib_s"),
        "s2_cuts_s": _arr("s2_cuts_s"),
        "s2_cuts_gib_s": _arr("s2_cuts_gib_s"),
        "s2_plots_s": _arr("s2_plots_s"),
        "s2_rss_node_gib": _arr("s2_rss_node_gib"),
        "total_e2e_s": _arr("total_e2e_s"),
    }

    cuts_plots = d["s2_cuts_s"] + d["s2_plots_s"]
    d["cuts_plots_s"] = cuts_plots
    d["overhead_s"] = np.maximum(
        0.0, d["total_e2e_s"] - (d["s1_core_s"] + d["s2_search_s"] + cuts_plots)
    )

    # Baseline index: zarr-lustre if present, else slowest E2E
    base_idx = backends.index("zarr-lustre") if "zarr-lustre" in backends else int(np.argmax(d["total_e2e_s"]))
    d["base_idx"] = base_idx
    d["base_name"] = backends[base_idx]
    d["e2e_speedup"] = d["total_e2e_s"][base_idx] / d["total_e2e_s"]
    d["write_speedup"] = d["s1_write_sum_s"][base_idx] / np.maximum(d["s1_write_sum_s"], 1e-6)
    d["search_speedup"] = d["s2_search_s"][base_idx] / d["s2_search_s"]
    d["cuts_speedup"] = d["s2_cuts_s"][base_idx] / d["s2_cuts_s"]
    return d


def _despine(ax: plt.Axes) -> None:
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)


def plot_e2e_walltime(ax: plt.Axes, d: dict[str, object], target_min: float | None = 10.0, title: str = "") -> None:
    x = np.arange(len(d["backends"]))
    width = 0.54

    s1 = d["s1_core_s"]
    s2 = d["s2_search_s"]
    cp = d["cuts_plots_s"]
    ov = d["overhead_s"]
    tot = d["total_e2e_s"]
    sp = d["e2e_speedup"]
    base_idx = int(d["base_idx"])

    ax.bar(x, s1, width, label="Stage 1: ducc0 + Write", color=PALETTE["blue"], edgecolor="white", linewidth=0.6)
    ax.bar(x, s2, width, bottom=s1, label="Stage 2: VASTER Search", color=PALETTE["vermillion"], edgecolor="white", linewidth=0.6)
    ax.bar(x, cp, width, bottom=s1 + s2, label="4D Cutouts + PNG Plots", color=PALETTE["amber"], edgecolor="white", linewidth=0.6)
    ax.bar(x, ov, width, bottom=s1 + s2 + cp, label="Slurm / Startup Overhead", color=PALETTE["light_gray"], edgecolor="white", linewidth=0.6)

    if target_min is not None and target_min > 0:
        target_s = target_min * 60.0
        ax.axhline(target_s, color=PALETTE["green"], linestyle=":", linewidth=1.35, zorder=4)
        ax.text(
            x[-1] + width * 0.48,
            target_s + float(np.max(tot)) * 0.015,
            f"{target_min:g}-min target ({target_s:.0f} s)",
            color=PALETTE["green"],
            fontsize=8.0,
            fontweight="bold",
            ha="right",
            va="bottom",
        )

    ymax = float(np.max(tot)) * 1.20
    for i, (xi, t_val, s_val) in enumerate(zip(x, tot, sp)):
        tag = f"{t_val:.0f} s ({t_val / 60.0:.1f} m)"
        if i != base_idx:
            tag += f"\n[{s_val:.2f}x faster]"
        else:
            tag += "\n[baseline]"
        ax.text(
            xi,
            t_val + ymax * 0.015,
            tag,
            ha="center",
            va="bottom",
            fontsize=8.1,
            fontweight="bold",
            color="#222222",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(d["labels"])
    ax.set_ylabel("Wall Time (s)")
    ax.set_ylim(0, ymax)
    if title:
        ax.set_title(title, pad=10)
    ax.legend(loc="upper right")
    ax.grid(axis="x", visible=False)
    _despine(ax)


def plot_s1_write_sum(ax: plt.Axes, d: dict[str, object], log_y: bool = True, title: str = "") -> None:
    x = np.arange(len(d["backends"]))
    width = 0.54
    wr = d["s1_write_sum_s"]
    sp = d["write_speedup"]
    base_idx = int(d["base_idx"])

    ax.bar(x, wr, width, color=d["colors"], edgecolor="white", linewidth=0.6)

    if log_y:
        ax.set_yscale("log")
        ymin = 100.0
        ymax = float(np.max(wr)) * 4.5
        ax.set_ylim(ymin, ymax)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}" if v >= 1 else f"{v:g}"))
        ax.grid(True, which="major", axis="y")
        ax.grid(True, which="minor", axis="y", alpha=0.35, linestyle=":")
    else:
        ymax = float(np.max(wr)) * 1.22
        ax.set_ylim(0, ymax)

    for i, (xi, val, s_val) in enumerate(zip(x, wr, sp)):
        lbl = f"{val:,.1f} s\n(baseline)" if i == base_idx else f"{val:,.1f} s\n({s_val:.1f}x faster)"
        y_pos = val * 1.18 if log_y else val + ymax * 0.015
        ax.text(xi, y_pos, lbl, ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#222222")

    # Note highlighting chunk storm & raw-daos vs zarr-daos write ratio
    note_lines = ["689 GiB = 70,560 x 10 MiB chunks", "(16 ranks, async write thread)"]
    if "zarr-daos" in d["backends"] and "raw-daos" in d["backends"]:
        iz = d["backends"].index("zarr-daos")
        ir = d["backends"].index("raw-daos")
        note_lines.append(f"raw-daos vs zarr-daos: {wr[iz] / wr[ir]:.2f}x faster")
    ax.text(
        0.97,
        0.96,
        "\n".join(note_lines),
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.7,
        color="#333333",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8F9FA", edgecolor="#CCCCCC", linewidth=0.7),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(d["labels"])
    ax.set_ylabel("Aggregate Write Time Across 16 Ranks (s)" + (" [log]" if log_y else ""))
    if title:
        ax.set_title(title, pad=10)
    ax.grid(axis="x", visible=False)
    _despine(ax)


def plot_s2_search_throughput(ax: plt.Axes, d: dict[str, object], title: str = "") -> None:
    x = np.arange(len(d["backends"]))
    width = 0.54
    rate = d["s2_search_gib_s"]
    wall = d["s2_search_s"]
    sp = d["search_speedup"]
    base_idx = int(d["base_idx"])

    ax.bar(x, rate, width, color=d["colors"], edgecolor="white", linewidth=0.6)

    ymax = float(np.max(rate)) * 1.24
    ax.set_ylim(0, ymax)

    for i, (xi, r_val, w_val, s_val) in enumerate(zip(x, rate, wall, sp)):
        if i == base_idx:
            lbl = f"{r_val:.2f} GiB/s\n({w_val:.1f} s)"
        else:
            lbl = f"{r_val:.2f} GiB/s\n({w_val:.1f} s, {s_val:.1f}x)"
        ax.text(xi, r_val + ymax * 0.015, lbl, ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#222222")

    # Compact RSS callout box in open upper-left whitespace above zarr-lustre bar
    rss_lines = ["Peak Node RSS (S1 / S2):"]
    for bk, r1, r2 in zip(d["backends"], d["s1_rss_node_gib"], d["s2_rss_node_gib"]):
        rss_lines.append(f"  {bk}: {r1:.1f} / {r2:.1f} GiB")
    ax.text(
        0.03,
        0.96,
        "\n".join(rss_lines),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.6,
        color="#333333",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8F9FA", edgecolor="#CCCCCC", linewidth=0.7),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(d["labels"])
    ax.set_ylabel("Effective Read + Filter Throughput (GiB/s)")
    if title:
        ax.set_title(title, pad=10)
    ax.grid(axis="x", visible=False)
    _despine(ax)


def plot_4d_cutouts(ax: plt.Axes, d: dict[str, object], title: str = "") -> None:
    x = np.arange(len(d["backends"]))
    width = 0.54
    cuts = d["s2_cuts_s"]
    cuts_rate = d["s2_cuts_gib_s"]
    sp = d["cuts_speedup"]
    base_idx = int(d["base_idx"])

    ax.bar(x, cuts, width, color=d["colors"], edgecolor="white", linewidth=0.6)

    ymax = float(np.max(cuts)) * 1.24
    ax.set_ylim(0, ymax)

    for i, (xi, c_val, r_val, s_val) in enumerate(zip(x, cuts, cuts_rate, sp)):
        rate_str = f"{r_val:.2f} GiB/s" if r_val > 0 else ""
        if i == base_idx:
            lbl = f"{c_val:.1f} s\n({rate_str})" if rate_str else f"{c_val:.1f} s"
        else:
            lbl = f"{c_val:.1f} s ({s_val:.2f}x)\n({rate_str})" if rate_str else f"{c_val:.1f} s ({s_val:.2f}x)"
        ax.text(xi, c_val + ymax * 0.015, lbl, ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#222222")

    ax.text(
        0.97,
        0.96,
        "15 x (1800, 8, 128, 128) cutouts\n13.18 GiB total (MPI-parallel reads)",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.7,
        color="#333333",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8F9FA", edgecolor="#CCCCCC", linewidth=0.7),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(d["labels"])
    ax.set_ylabel("4D Cutout Extraction Latency (s)")
    if title:
        ax.set_title(title, pad=10)
    ax.grid(axis="x", visible=False)
    _despine(ax)


def save_fig(fig: plt.Figure, out_stem: Path, dpi: int) -> None:
    fig.savefig(out_stem.with_suffix(".pdf"))
    fig.savefig(out_stem.with_suffix(".png"), dpi=dpi)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot 8-node storage backend comparison figures.")
    ap.add_argument(
        "csv_path",
        type=Path,
        nargs="?",
        default=Path("${OSTRICH_HOME:-/lustre/home/nx01/nx01/adrianj/ostrich}/backend_comparison_8n.csv"),
        help="Path to backend_comparison_8n.csv",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("${OSTRICH_HOME:-/lustre/home/nx01/nx01/adrianj/ostrich}/backend_cmp_figures"),
        help="Output directory for PDF and PNG figures",
    )
    ap.add_argument("--dpi", type=int, default=300, help="PNG output DPI (default: 300)")
    ap.add_argument("--target-min", type=float, default=10.0, help="Wall-time target line in minutes (0 to disable)")
    ap.add_argument("--linear-write", action="store_true", help="Use linear Y-axis for Stage 1 write_sum panel")
    args = ap.parse_args()

    configure_style()
    d = load_comparison(args.csv_path)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    target_min = args.target_min if args.target_min > 0 else None
    log_write = not args.linear_write

    # 1. Combined 2x2 publication figure
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.6), constrained_layout=True)
    plot_e2e_walltime(axes[0, 0], d, target_min=target_min, title="(a) End-to-End Wall-Time Breakdown")
    plot_s1_write_sum(axes[0, 1], d, log_y=log_write, title="(b) Stage 1 Aggregate Write Time (write_sum)")
    plot_s2_search_throughput(axes[1, 0], d, title="(c) Stage 2 Search Throughput (Read + Filter)")
    plot_4d_cutouts(axes[1, 1], d, title="(d) 4D Candidate Cutout Latency")
    fig.suptitle(
        f"VASTER 4D Storage Backend Comparison on NextGenIO ({d['nodes']} Nodes / {d['cores']} Cores, 689 GiB Cube)",
        fontsize=11.5,
        fontweight="bold",
    )
    save_fig(fig, args.out_dir / "backend_comparison_4panel", args.dpi)

    # 2. Individual single-panel figures (for single-column LaTeX or slides)
    singles = [
        ("fig1_backend_e2e_walltime", lambda ax: plot_e2e_walltime(ax, d, target_min=target_min, title="End-to-End Wall-Time Breakdown")),
        ("fig2_backend_s1_write_sum", lambda ax: plot_s1_write_sum(ax, d, log_y=log_write, title="Stage 1 Aggregate Write Time (write_sum)")),
        ("fig3_backend_s2_search_throughput", lambda ax: plot_s2_search_throughput(ax, d, title="Stage 2 Search Throughput (Read + Filter)")),
        ("fig4_backend_4d_cutouts", lambda ax: plot_4d_cutouts(ax, d, title="4D Candidate Cutout Latency")),
    ]
    for stem, fn in singles:
        f_single, ax_s = plt.subplots(figsize=(5.8, 4.3), constrained_layout=True)
        fn(ax_s)
        save_fig(f_single, args.out_dir / stem, args.dpi)

    print(f"Generated 5 figures (PDF + {args.dpi} DPI PNG) in {args.out_dir}:")
    for p in sorted(args.out_dir.glob("*")):
        print(f"  {p.name} ({p.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
