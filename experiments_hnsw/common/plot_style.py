"""Shared matplotlib styling conforming to the figure skill (references/figures.pdf)."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def apply_style():
    """Apply Arial font and clean publication-style defaults."""
    plt.rcParams.update({
        "font.family": "Arial",
        "font.sans-serif": ["Arial"],
        "font.size": 18,
        "axes.labelsize": 20,
        "axes.titlesize": 20,
        "xtick.labelsize": 18,
        "ytick.labelsize": 18,
        "legend.fontsize": 18,
        "axes.edgecolor": "#000000",
        "axes.linewidth": 1.1,
        "grid.color": "#D9D9D9",
        "grid.linewidth": 0.6,
        "savefig.dpi": 150,
        "figure.dpi": 150,
    })


PALETTE_2 = ["#FFFFFF", "#1A1A1A"]
PALETTE_3 = ["#FFFFFF", "#808080", "#1A1A1A"]
PALETTE_4 = ["#FFFFFF", "#BFBFBF", "#666666", "#1A1A1A"]
PALETTE_5 = ["#FFFFFF", "#D9D9D9", "#999999", "#555555", "#1A1A1A"]


def plot_grouped_bars(
    out_path,
    categories,
    series_names,
    data,
    ylabel,
    xlabel="",
    ylim=None,
    yticks=None,
    colors=None,
    figsize=(8.0, 4.5),
    ref_line=None,
    legend_ncol=None,
    xticklabels=None,
):
    """Plot a single-level grouped bar chart (figures.pdf p.2-3, 19)."""
    apply_style()
    n_cat = len(categories)
    n_ser = len(series_names)
    assert n_cat <= 5, f"Single-level X-axis supports at most 5 items (got {n_cat})"
    assert n_ser <= 6, f"At most 6 bars per group (got {n_ser})"
    assert n_cat * n_ser <= 24, f"At most 24 bars total (got {n_cat * n_ser})"

    if colors is None:
        colors = (
            PALETTE_2 if n_ser == 2
            else PALETTE_3 if n_ser == 3
            else PALETTE_4 if n_ser == 4
            else PALETTE_5[:n_ser]
        )

    fig, ax = plt.subplots(figsize=figsize)
    x = np.arange(n_cat, dtype=float)
    total_w = 0.72 if n_ser > 1 else 0.48
    bar_w = total_w / n_ser

    for s_idx, s_name in enumerate(series_names):
        vals = [data[(cat, s_name)] for cat in categories]
        offsets = (s_idx - (n_ser - 1) / 2.0) * bar_w
        ax.bar(
            x + offsets,
            vals,
            width=bar_w,
            color=colors[s_idx],
            edgecolor="#000000",
            linewidth=0.9,
            label=s_name,
            zorder=3,
        )

    if ref_line is not None:
        ax.axhline(ref_line, color="#808080", linestyle="--", linewidth=0.9, zorder=2)

    ax.set_ylabel(ylabel, fontweight="bold", fontsize=20, labelpad=8)
    if xlabel:
        ax.set_xlabel(xlabel, fontweight="bold", fontsize=20, labelpad=8)
    if ylim is not None:
        ax.set_ylim(ylim)
    if yticks is not None:
        ax.set_yticks(yticks)
    ax.yaxis.grid(True, zorder=0)
    ax.set_axisbelow(True)

    lbls = xticklabels if xticklabels is not None else categories
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=18)
    ax.tick_params(axis="x", length=0, pad=8)
    ax.tick_params(axis="y", labelsize=18)

    if n_ser > 1:
        if legend_ncol is not None:
            ncol = legend_ncol
        elif n_ser >= 4 or sum(len(s) for s in series_names) > 38:
            ncol = 2
        else:
            ncol = n_ser
        n_rows = (n_ser + ncol - 1) // ncol
        y_anchor = 1.22 if n_rows == 1 else 1.34
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, y_anchor),
            ncol=ncol,
            frameon=False,
            fontsize=18,
            handlelength=1.2,
            handletextpad=0.5,
            columnspacing=1.2,
        )

    fig.savefig(out_path, dpi=150, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def plot_hierarchical_bars(
    out_path,
    top_groups,
    sub_groups,
    series_names,
    data,
    ylabel,
    ylim=None,
    yticks=None,
    sub_axis_label="",
    colors=None,
    figsize=(8.0, 4.5),
    ref_line=None,
):
    """Plot a 2-level hierarchical grouped bar chart (figures.pdf p.10-14, 17)."""
    apply_style()
    n_top = len(top_groups)
    n_sub = len(sub_groups)
    n_ser = len(series_names)
    assert n_top * n_sub <= 4, "2-level X-axis supports at most 4 groups"
    assert n_ser <= 6, "At most 6 bars per group"
    assert n_top * n_sub * n_ser <= 24, "At most 24 bars total"

    if colors is None:
        colors = PALETTE_2 if n_ser == 2 else (PALETTE_3 if n_ser == 3 else PALETTE_4[:n_ser])

    fig, ax = plt.subplots(figsize=figsize)
    x = np.arange(n_top * n_sub, dtype=float)
    total_w = 0.72
    bar_w = total_w / n_ser

    for s_idx, s_name in enumerate(series_names):
        vals = [data[(t, sb, s_name)] for t in top_groups for sb in sub_groups]
        offsets = (s_idx - (n_ser - 1) / 2.0) * bar_w
        ax.bar(
            x + offsets,
            vals,
            width=bar_w,
            color=colors[s_idx],
            edgecolor="#000000",
            linewidth=0.9,
            label=s_name,
            zorder=3,
        )

    if ref_line is not None:
        ax.axhline(ref_line, color="#808080", linestyle="--", linewidth=0.9, zorder=2)

    ax.set_ylabel(ylabel, fontweight="bold", fontsize=20, labelpad=8)
    if ylim is not None:
        ax.set_ylim(ylim)
    if yticks is not None:
        ax.set_yticks(yticks)
    ax.yaxis.grid(True, zorder=0)
    ax.set_axisbelow(True)

    sub_labels = [sb for _ in top_groups for sb in sub_groups]
    ax.set_xticks(x)
    ax.set_xticklabels(sub_labels, fontsize=18)
    ax.tick_params(axis="x", length=0, pad=8)
    ax.tick_params(axis="y", labelsize=18)
    ax.set_xlim(-0.5, n_top * n_sub - 0.5)

    for t_idx, t_name in enumerate(top_groups):
        center = t_idx * n_sub + (n_sub - 1) / 2.0
        ax.text(
            center, -0.22, t_name,
            ha="center", va="top", fontsize=18, fontweight="bold",
            transform=ax.get_xaxis_transform(),
        )
    for b_idx in range(n_top + 1):
        xpos = b_idx * n_sub - 0.5
        ax.plot(
            [xpos, xpos], [0.0, -0.35],
            color="#000000", linewidth=1.1, clip_on=False,
            transform=ax.get_xaxis_transform(),
        )

    if sub_axis_label:
        ax.text(
            0.5, -0.40, sub_axis_label,
            ha="center", va="top", fontsize=20, fontweight="bold",
            transform=ax.transAxes,
        )

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.22),
        ncol=n_ser,
        frameon=False,
        fontsize=18,
        handlelength=1.2,
        handletextpad=0.5,
        columnspacing=1.5,
    )

    fig.savefig(out_path, dpi=150, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def plot_recall_sweep(
    out_path,
    ef_values,
    series_list,
    ylabel,
    xlabel="Search Width (efSearch)",
    ylim=(0.5, 1.02),
    figsize=(8.0, 4.5),
):
    """Plot recall vs efSearch curves with Arial font and distinct line/marker styles."""
    apply_style()
    fig, ax = plt.subplots(figsize=figsize)
    x = np.arange(len(ef_values), dtype=float)
    for item in series_list:
        ax.plot(
            x,
            item["values"],
            label=item["label"],
            color=item["color"],
            linestyle=item.get("linestyle", "-"),
            marker=item.get("marker", "o"),
            linewidth=item.get("linewidth", 2.0),
            markersize=item.get("markersize", 6),
            zorder=item.get("zorder", 3),
        )

    ax.set_ylabel(ylabel, fontweight="bold", fontsize=18, labelpad=8)
    ax.set_xlabel(xlabel, fontweight="bold", fontsize=18, labelpad=8)
    ax.set_ylim(ylim)
    ax.set_xticks(x)
    ax.set_xticklabels([str(e) for e in ef_values], fontsize=15)
    ax.tick_params(axis="y", labelsize=15)
    ax.yaxis.grid(True, zorder=0)
    ax.xaxis.grid(True, alpha=0.4, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        frameon=False,
        fontsize=13,
        handlelength=2.0,
    )
    fig.savefig(out_path, dpi=150, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
