#!/usr/bin/env python3
"""Plot the star memory-capacity sweep, in the layout of tools/scaling.

    python tools/memcap/plot.py            # -> memcap_out/star_memcap.png
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "memcap_out"
)

INK = "#000000"

# Same rc block as tools/scaling/plot_scaling.py, so the figures sit together.
PAPER_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9,
    "axes.linewidth": 0.8,
    "axes.edgecolor": INK,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "grid.color": "#9a9a9a",
    "grid.linestyle": ":",
    "grid.linewidth": 0.6,
    "legend.fontsize": 7.5,
    "legend.borderpad": 0.35,
    "legend.labelspacing": 0.25,
    "legend.handlelength": 1.9,
    "legend.handletextpad": 0.5,
    "legend.borderaxespad": 0.4,
    "legend.framealpha": 1.0,
    "legend.edgecolor": INK,
    "legend.fancybox": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
}

# Color, marker and dash are bound to the GPU count, as the variants are in
# tools/scaling. Colors are the dataviz palette's first three slots.
SIZES = {
    4: {"color": "#2a78d6", "marker": "s", "dash": "-"},
    6: {"color": "#eb6834", "marker": "D", "dash": "--"},
    8: {"color": "#1baf7a", "marker": "v", "dash": "-."},
}

CAPTION = (
    "AllGather, n-GPU star, T=4. Capacity in per-GPU shards. "
    "Left: lines are n^2 + n*max(0, 1-c); markers are LP solves."
)


def load():
    with open(os.path.join(OUT_DIR, "star_exp.json")) as fh:
        return json.load(fh)


def rows(data, which, n):
    key = "gpu_cap" if which == "gpu" else "sw_cap"
    out = [
        r
        for r in data[which]
        if r["n"] == n and r["feasible"] and r[key] is not None
    ]
    out.sort(key=lambda r: r[key])
    return out, key


def overhead(r):
    return 100.0 * (r["traffic"] - r["baseline"]) / r["baseline"]


def style(ax, xlabel, ylabel, title):
    ax.set_title(title, color=INK, pad=4)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.tick_params(colors=INK, direction="out")
    ax.grid(axis="y", zorder=0)
    ax.set_axisbelow(True)


def draw(data, path, dpi=300):
    ns = sorted(SIZES)
    mk = dict(markersize=3.6, markeredgewidth=0.8, linestyle="none", zorder=3)

    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(1, 3, figsize=(8.25, 2.5))

        ax = axes[0]
        grid = np.linspace(0, 2.05, 400)
        for n in ns:
            s = SIZES[n]
            ax.plot(
                grid,
                100.0 * np.maximum(0.0, 1.0 - grid) / n,
                color=s["color"],
                linestyle=s["dash"],
                linewidth=1.1,
                zorder=2,
                label=f"n = {n}",
            )
            rs, key = rows(data, "gpu", n)
            ax.plot(
                [r[key] for r in rs],
                [overhead(r) for r in rs],
                color=s["color"],
                marker=s["marker"],
                markerfacecolor="white",
                **mk,
            )
        ax.set_xlim(0, 2.1)
        ax.set_ylim(0, 34)
        style(ax, "GPU buffer capacity", "Traffic overhead (%)", "GPU buffer")
        ax.legend(loc="upper right")

        ax = axes[1]
        ax.plot([0, 1], [0, 1], color="#9a9a9a", linewidth=0.8, zorder=1)
        ax.plot([1, 2.1], [1, 1], color="#9a9a9a", linewidth=0.8, zorder=1)
        for n in ns:
            s = SIZES[n]
            rs, key = rows(data, "gpu", n)
            ax.plot(
                [r[key] for r in rs],
                [r["peak_residency"] for r in rs],
                color=s["color"],
                marker=s["marker"],
                markerfacecolor="white",
                label=f"n = {n}",
                **mk,
            )
        ax.set_xlim(0, 2.1)
        ax.set_ylim(0, 1.6)
        style(ax, "GPU buffer capacity", "Peak residency (shards)", "Residency")
        ax.legend(loc="upper right")

        ax = axes[2]
        for n in ns:
            s = SIZES[n]
            rs, key = rows(data, "switch", n)
            ax.plot(
                [r[key] for r in rs],
                [overhead(r) for r in rs],
                color=s["color"],
                marker=s["marker"],
                markerfacecolor="white",
                linestyle=s["dash"],
                linewidth=1.1,
                markersize=3.6,
                markeredgewidth=0.8,
                zorder=3,
                label=f"n = {n}",
            )
        ax.set_xlim(0, 4.2)
        ax.set_ylim(0, 34)
        style(ax, "Switch buffer capacity", "Traffic overhead (%)", "Switch buffer")
        ax.legend(loc="upper right")

        fig.tight_layout(rect=(0, 0.1, 1, 1))
        fig.text(
            0.5,
            0.015,
            CAPTION,
            ha="center",
            va="bottom",
            fontsize=8,
            color=INK,
            wrap=True,
        )
        fig.savefig(path, dpi=dpi)
        plt.close(fig)
    return path


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    print("wrote", draw(load(), os.path.join(OUT_DIR, "star_memcap.png")))
