#!/usr/bin/env python3
"""Generate publication-ready strong-scaling figures from strong_scaling_summary.csv."""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, ScalarFormatter
import numpy as np

# Colorblind-safe Okabe-Ito palette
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


def load_summary(csv_path: Path) -> dict[str, np.ndarray]:
    with csv_path.open("r", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"No data rows found in {csv_path}")

    rows.sort(key=lambda r: int(r["nodes"]))
    int_cols = ("nodes", "cores", "s1_ranks", "s2_ranks")
    float_cols = (
        "s1_core_s",
        "s1_e2e_s",
        "s1_gib_s",
        "s2_search_s",
        "s2_search_gib_s",
        "s2_cuts_s",
        "s2_plots_s",
        "s2_core_s",
        "s2_e2e_s",
        "total_e2e_s",
        "e2e_eff_gib_s",
        "s1_speedup",
        "s1_eff_pct",
        "s2_search_speedup",
        "s2_search_eff_pct",
        "e2e_speedup",
        "e2e_eff_pct",
        "s1_rss_node_gib",
        "s2_rss_node_gib",
    )

    d: dict[str, np.ndarray] = {}
    for col in int_cols:
        d[col] = np.array([int(r[col]) for r in rows], dtype=int)
    for col in float_cols:
        d[col] = np.array([float(r[col]) for r in rows], dtype=float)

    # Derived series for breakdown & combined core scaling
    d["cuts_plots_s"] = d["s2_cuts_s"] + d["s2_plots_s"]
    d["overhead_s"] = np.maximum(
        0.0, d["total_e2e_s"] - (d["s1_core_s"] + d["s2_search_s"] + d["cuts_plots_s"])
    )
    core_comb = d["s1_core_s"] + d["s2_search_s"]
    scale = d["nodes"] / float(d["nodes"][0])
    d["core_speedup"] = core_comb[0] / core_comb
    d["core_eff_pct"] = 100.0 * d["core_speedup"] / scale

    # Stage 1 theoretical ceiling from 45 time slabs distributed across 2*N ranks
    base_max_slabs = math.ceil(45 / (2 * int(d["nodes"][0])))
    d["s1_quant_ceiling"] = np.array(
        [base_max_slabs / math.ceil(45 / (2 * int(n))) for n in d["nodes"]], dtype=float
    )
    return d


def _despine(ax: plt.Axes, keep_top: bool = False) -> None:
    ax.spines["right"].set_visible(False)
    if not keep_top:
        ax.spines["top"].set_visible(False)


def _add_cores_top_axis(ax: plt.Axes, nodes: np.ndarray, cores: np.ndarray, log2_x: bool = False) -> None:
    ax_top = ax.twiny()
    if log2_x:
        ax_top.set_xscale("log", base=2)
    ax_top.set_xlim(ax.get_xlim())
    ax_top.xaxis.set_major_locator(FixedLocator(nodes.tolist()))
    ax_top.set_xticklabels([str(c) for c in cores])
    ax_top.set_xlabel("Physical CPU Cores", labelpad=5, fontsize=8.8, color="#333333")
    ax_top.spines["right"].set_visible(False)
    ax_top.spines["top"].set_color("#555555")
    ax_top.tick_params(axis="x", labelsize=8.2, colors="#333333", length=3)
    ax_top.grid(False)


def plot_walltime(ax: plt.Axes, d: dict[str, np.ndarray], target_min: float | None = 10.0, title: str = "") -> None:
    x = np.arange(len(d["nodes"]))
    width = 0.56

    s1 = d["s1_core_s"]
    s2 = d["s2_search_s"]
    cp = d["cuts_plots_s"]
    ov = d["overhead_s"]

    ax.bar(x, s1, width, label="Stage 1: ducc0 -> DAOS", color=PALETTE["blue"], edgecolor="white", linewidth=0.5)
    ax.bar(x, s2, width, bottom=s1, label="Stage 2: VASTER Search", color=PALETTE["vermillion"], edgecolor="white", linewidth=0.5)
    ax.bar(x, cp, width, bottom=s1 + s2, label="4D Cutouts + PNG Plots", color=PALETTE["amber"], edgecolor="white", linewidth=0.5)
    ax.bar(x, ov, width, bottom=s1 + s2 + cp, label="Slurm / Startup Overhead", color=PALETTE["light_gray"], edgecolor="white", linewidth=0.5)

    if target_min is not None and target_min > 0:
        target_s = target_min * 60.0
        ax.axhline(target_s, color=PALETTE["green"], linestyle=":", linewidth=1.3, zorder=4)
        ax.text(
            x[-1] + width * 0.48,
            target_s + max(d["total_e2e_s"]) * 0.015,
            f"{target_min:g}-min target ({target_s:.0f} s)",
            color=PALETTE["green"],
            fontsize=8.0,
            fontweight="bold",
            ha="right",
            va="bottom",
        )

    ymax = float(np.max(d["total_e2e_s"])) * 1.18
    for xi, tot in zip(x, d["total_e2e_s"]):
        ax.text(
            xi,
            tot + ymax * 0.015,
            f"{tot:.0f} s\n({tot / 60.0:.1f} m)",
            ha="center",
            va="bottom",
            fontsize=8.1,
            fontweight="bold",
            color="#222222",
        )

    ax.set_xticks(x)
    ax.set_xticklabels([f"{n}N\n({c}c)" for n, c in zip(d["nodes"], d["cores"])])
    ax.set_xlabel("Cluster Size (Nodes / Cores)")
    ax.set_ylabel("Wall Time (s)")
    ax.set_ylim(0, ymax)
    if title:
        ax.set_title(title, pad=10)
    ax.legend(loc="upper right")
    _despine(ax)


def plot_speedup(ax: plt.Axes, d: dict[str, np.ndarray], title: str = "") -> None:
    nodes = d["nodes"]
    base_n = float(nodes[0])
    ideal = nodes / base_n

    ax.plot(nodes, ideal, linestyle="--", color=PALETTE["slate"], linewidth=1.2, label="Ideal linear")
    ax.plot(
        nodes,
        d["s1_quant_ceiling"],
        linestyle=":",
        color=PALETTE["sky"],
        linewidth=1.4,
        label="Stage 1 slab limit (45 slabs)",
    )
    ax.plot(nodes, d["s1_speedup"], marker="o", markersize=6, linewidth=2.0, color=PALETTE["blue"], label="Stage 1 Core (ducc0)")
    ax.plot(nodes, d["core_speedup"], marker="D", markersize=5.2, linewidth=1.8, color=PALETTE["green"], label="Core Pipeline (S1 + S2)")
    ax.plot(nodes, d["e2e_speedup"], marker="s", markersize=5.8, linewidth=2.0, color=PALETTE["purple"], label="End-to-End Wall")
    ax.plot(nodes, d["s2_search_speedup"], marker="^", markersize=6, linewidth=1.7, linestyle="-.", color=PALETTE["vermillion"], label="Stage 2 Search")

    # Annotate final node-count speedups cleanly without overlap
    n_last = nodes[-1]
    offsets = [
        (d["s1_speedup"][-1], PALETTE["blue"], (6, 2)),
        (d["core_speedup"][-1], PALETTE["green"], (6, -4)),
        (d["e2e_speedup"][-1], PALETTE["purple"], (6, -3)),
    ]
    for val, col, (dx, dy) in offsets:
        ax.annotate(
            f"{val:.2f}x",
            xy=(n_last, val),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.2,
            fontweight="bold",
            color=col,
            va="center",
        )

    ax.set_xlim(0.6, nodes[-1] * 1.15)
    ax.set_ylim(0.5, ideal[-1] * 1.08)
    ax.set_xticks(nodes)
    ax.set_xlabel("Nodes")
    ax.set_ylabel("Speedup (x)")
    if title:
        ax.set_title(title, pad=26)
    ax.legend(loc="upper left", ncol=1)
    _despine(ax, keep_top=True)
    _add_cores_top_axis(ax, nodes, d["cores"], log2_x=False)


def plot_efficiency(ax: plt.Axes, d: dict[str, np.ndarray], title: str = "") -> None:
    nodes = d["nodes"]
    ax.axhline(100.0, linestyle="--", color=PALETTE["slate"], linewidth=1.2, label="Ideal (100%)")

    ax.plot(nodes, d["s1_eff_pct"], marker="o", markersize=6, linewidth=2.0, color=PALETTE["blue"], label="Stage 1 Core")
    ax.plot(nodes, d["core_eff_pct"], marker="D", markersize=5.2, linewidth=1.8, color=PALETTE["green"], label="Core Pipeline (S1 + S2)")
    ax.plot(nodes, d["e2e_eff_pct"], marker="s", markersize=5.8, linewidth=2.0, color=PALETTE["purple"], label="End-to-End Wall")
    ax.plot(nodes, d["s2_search_eff_pct"], marker="^", markersize=6, linewidth=1.7, linestyle="-.", color=PALETTE["vermillion"], label="Stage 2 Search")

    # Direct labels for key points (skip 100% pile-up at baseline node)
    for n, e_s1, e_e2e in zip(nodes[1:], d["s1_eff_pct"][1:], d["e2e_eff_pct"][1:]):
        ax.annotate(
            f"{e_s1:.1f}%",
            xy=(n, e_s1),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            fontsize=8.0,
            fontweight="bold",
            color=PALETTE["blue"],
        )
        ax.annotate(
            f"{e_e2e:.1f}%",
            xy=(n, e_e2e),
            xytext=(0, -13),
            textcoords="offset points",
            ha="center",
            fontsize=8.0,
            fontweight="bold",
            color=PALETTE["purple"],
        )

    ax.set_xscale("log", base=2)
    ax.set_xlim(nodes[0] * 0.82, nodes[-1] * 1.25)
    ax.xaxis.set_major_locator(FixedLocator(nodes.tolist()))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.set_ylim(50.0, 112.0)
    ax.set_xlabel("Nodes (log2 scale)")
    ax.set_ylabel("Parallel Efficiency (%)")
    if title:
        ax.set_title(title, pad=26)
    ax.legend(loc="lower left", ncol=2)
    _despine(ax, keep_top=True)
    _add_cores_top_axis(ax, nodes, d["cores"], log2_x=True)


def plot_throughput(ax: plt.Axes, d: dict[str, np.ndarray], title: str = "") -> None:
    nodes = d["nodes"]

    ax.plot(
        nodes,
        d["s2_search_gib_s"],
        marker="^",
        markersize=6.5,
        linewidth=2.1,
        color=PALETTE["vermillion"],
        label="Stage 2 Read + Filter (DAOS)",
    )
    ax.plot(
        nodes,
        d["s1_gib_s"],
        marker="o",
        markersize=6.0,
        linewidth=2.0,
        color=PALETTE["blue"],
        label="Stage 1 Image + Write (DAOS)",
    )
    ax.plot(
        nodes,
        d["e2e_eff_gib_s"],
        marker="s",
        markersize=5.4,
        linewidth=1.7,
        linestyle="--",
        color=PALETTE["green"],
        label="End-to-End Effective (689 GiB)",
    )

    for i, (n, r2, r1) in enumerate(zip(nodes, d["s2_search_gib_s"], d["s1_gib_s"])):
        dx = 0 if i < len(nodes) - 1 else -4
        ax.annotate(
            f"{r2:.2f}",
            xy=(n, r2),
            xytext=(dx, 7),
            textcoords="offset points",
            ha="center",
            fontsize=8.1,
            fontweight="bold",
            color=PALETTE["vermillion"],
        )
        # Annotate Stage 1 throughput at 1N, 4N, 8N to keep 1N/2N tidy
        if i in (0, len(nodes) - 2, len(nodes) - 1):
            ax.annotate(
                f"{r1:.2f}",
                xy=(n, r1),
                xytext=(0, 6),
                textcoords="offset points",
                ha="center",
                fontsize=7.9,
                fontweight="bold",
                color=PALETTE["blue"],
            )

    # Compact RSS stability callout box
    rss_txt = (
        f"Peak Node RSS (1-{nodes[-1]}N):\n"
        f"  Stage 1: {d['s1_rss_node_gib'].min():.1f}-{d['s1_rss_node_gib'].max():.1f} GiB/node\n"
        f"  Stage 2: {d['s2_rss_node_gib'].min():.1f}-{d['s2_rss_node_gib'].max():.1f} GiB/node"
    )
    ax.text(
        0.97,
        0.34,
        rss_txt,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.8,
        color="#333333",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8F9FA", edgecolor="#CCCCCC", linewidth=0.7),
    )

    ax.set_xlim(0.6, nodes[-1] * 1.12)
    ax.set_ylim(0.0, float(np.max(d["s2_search_gib_s"])) * 1.16)
    ax.set_xticks(nodes)
    ax.set_xlabel("Nodes")
    ax.set_ylabel("Effective Throughput (GiB/s)")
    if title:
        ax.set_title(title, pad=26)
    ax.legend(loc="upper left")
    _despine(ax, keep_top=True)
    _add_cores_top_axis(ax, nodes, d["cores"], log2_x=False)


def save_fig(fig: plt.Figure, out_stem: Path, dpi: int) -> None:
    fig.savefig(out_stem.with_suffix(".pdf"))
    fig.savefig(out_stem.with_suffix(".png"), dpi=dpi)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot strong-scaling figures from strong_scaling_summary.csv.")
    ap.add_argument(
        "csv_path",
        type=Path,
        nargs="?",
        default=Path("${OSTRICH_HOME:-/lustre/home/nx01/nx01/adrianj/ostrich}/strong_scaling_summary.csv"),
        help="Path to strong_scaling_summary.csv",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("${OSTRICH_HOME:-/lustre/home/nx01/nx01/adrianj/ostrich}/scaling_figures"),
        help="Output directory for PDF and PNG figures",
    )
    ap.add_argument("--dpi", type=int, default=300, help="PNG output DPI (default: 300)")
    ap.add_argument("--target-min", type=float, default=10.0, help="Wall-time target line in minutes (0 to disable)")
    args = ap.parse_args()

    configure_style()
    d = load_summary(args.csv_path)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    target_min = args.target_min if args.target_min > 0 else None

    # 1. Combined 2x2 publication figure
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.6), constrained_layout=True)
    plot_walltime(axes[0, 0], d, target_min=target_min, title="(a) End-to-End Wall-Time Breakdown")
    plot_speedup(axes[0, 1], d, title="(b) Strong-Scaling Speedup vs. Ideal")
    plot_efficiency(axes[1, 0], d, title="(c) Parallel Efficiency")
    plot_throughput(axes[1, 1], d, title="(d) Effective DAOS Pipeline Throughput")
    fig.suptitle(
        "VASTER 4D Radio Transient Pipeline Strong Scaling on NextGenIO (raw-daos, 1800 x 8 x 3584 x 3584, 689 GiB)",
        fontsize=11.5,
        fontweight="bold",
    )
    save_fig(fig, args.out_dir / "strong_scaling_4panel", args.dpi)

    # 2. Individual single-panel figures (for single-column LaTeX or slides)
    singles = [
        ("fig1_walltime_breakdown", lambda ax: plot_walltime(ax, d, target_min=target_min, title="End-to-End Wall-Time Breakdown")),
        ("fig2_speedup", lambda ax: plot_speedup(ax, d, title="Strong-Scaling Speedup vs. Ideal")),
        ("fig3_efficiency", lambda ax: plot_efficiency(ax, d, title="Parallel Efficiency")),
        ("fig4_throughput", lambda ax: plot_throughput(ax, d, title="Effective DAOS Pipeline Throughput")),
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
