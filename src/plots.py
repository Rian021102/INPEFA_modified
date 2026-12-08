"""Figures: all wells side by side (GR, GR motifs, INPEFA), and the well-by-well
DTW matrix."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

from inpefa import NEG_INFL, NEG_TREND, POS_INFL, POS_TREND, meaning
from motifs import BELL, CYLINDRICAL, FUNNEL, MOTIF_SCALES, SERRATED, SYMMETRICAL

COLORS = {POS_TREND: "#cfe8cf", NEG_TREND: "#f6dcc0",   # trend shading
          NEG_INFL: "tab:blue", POS_INFL: "tab:red"}   # inflection-point lines
MOTIF_COLORS = {CYLINDRICAL: "#e0b100", FUNNEL: "#e8743b", BELL: "#8e6bbf",
                SYMMETRICAL: "#2a9d8f", SERRATED: "#9a9a9a"}   # "none" left blank


def _runs(values):
    """(start, end, value) of each run of equal values."""
    edges = np.flatnonzero(values[1:] != values[:-1]) + 1
    starts = np.r_[0, edges]
    ends = np.r_[edges, len(values)] - 1
    return [(s, e, values[s]) for s, e in zip(starts, ends)]


def plot_wells(tables, top, base, out_path):
    """
    All wells side by side on measured depth: GR; the Emery & Myers GR
    motifs (one column per scale in MOTIF_SCALES, medium-term left); and
    INPEFA with the Li et al. (2023) characteristics -- long-term trends
    shaded, long-term inflection points thick, medium-term ones thin.
    """
    wells = list(tables)
    ratios = []
    for i in range(len(wells)):
        ratios += [1.0, 0.3, 1.0] + ([0.35] if i < len(wells) - 1 else [])
    fig = plt.figure(figsize=(max(11.0, 2.8 * len(wells)), 13))
    gs = gridspec.GridSpec(1, len(ratios), width_ratios=ratios, wspace=0.08,
                           left=0.04, right=0.995, top=0.92, bottom=0.13)
    ax0 = None
    for i, well in enumerate(wells):
        t = tables[well]
        depth = t["DEPTH"].to_numpy()
        ax_gr = fig.add_subplot(gs[4 * i], sharey=ax0)
        ax0 = ax0 or ax_gr
        ax_mo = fig.add_subplot(gs[4 * i + 1], sharey=ax0)
        ax_in = fig.add_subplot(gs[4 * i + 2], sharey=ax0)

        ax_gr.plot(t["GR"], depth, color="green", lw=0.3)
        ax_gr.set_xlim(0, 200)
        ax_gr.set_xticks([0, 100])

        long_term = t["long_term"].to_numpy()
        for s, e, ch in _runs(long_term):
            if ch in (POS_TREND, NEG_TREND):
                ax_in.axhspan(depth[s], depth[e], color=COLORS[ch], lw=0, zorder=0)
        ax_in.plot(t["INPEFA"], depth, color="black", lw=0.6, zorder=2)
        for scale, lw, alpha in (("medium_term", 0.5, 0.5), ("long_term", 1.6, 0.95)):
            for d, ch in zip(depth, t[scale]):
                if ch in (POS_INFL, NEG_INFL):
                    ax_in.axhline(d, color=COLORS[ch], lw=lw, alpha=alpha, zorder=1)
        ax_in.set_xlim(-1.05, 1.05)
        ax_in.set_xticks([-0.5, 0.5])

        n = len(MOTIF_SCALES)
        for k, scale in enumerate(MOTIF_SCALES):
            for s, e, m in _runs(t[f"{scale}_motif"].to_numpy()):
                if m in MOTIF_COLORS:
                    ax_mo.axhspan(depth[s], depth[e], xmin=k / n, xmax=(k + 1) / n,
                                  color=MOTIF_COLORS[m], lw=0)
        ax_mo.set_xlim(0, n)
        ax_mo.set_xticks(np.arange(n) + 0.5)
        ax_mo.set_xticklabels([sc.split("_")[0][0].upper() for sc in MOTIF_SCALES])
        ax_mo.axvline(1, color="white", lw=0.8)

        ax_gr.set_xlabel("GR (API)", fontsize=8)
        ax_in.set_xlabel("INPEFA", fontsize=8)
        ax_mo.set_xlabel("motif", fontsize=8)
        for ax in (ax_gr, ax_mo, ax_in):
            if ax is not ax_mo:
                ax.grid(alpha=0.3)
            ax.tick_params(labelsize=7)
            if ax is not ax0:
                plt.setp(ax.get_yticklabels(), visible=False)
        x = (ax_gr.get_position().x0 + ax_in.get_position().x1) / 2
        fig.text(x, 0.93, well, ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax0.set_ylim(base, top)
    ax0.set_ylabel("measured depth (ft)")
    order = (POS_TREND, NEG_INFL, NEG_TREND, POS_INFL)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[c]) if "trend" in c
               else plt.Line2D([], [], color=COLORS[c], lw=2) for c in order]
    fig.legend(handles, [meaning(c) for c in order], loc="lower center", ncol=4, fontsize=10,
               bbox_to_anchor=(0.5, 0.055))
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in MOTIF_COLORS.values()],
               list(MOTIF_COLORS) + [], loc="lower center", ncol=len(MOTIF_COLORS), fontsize=10,
               title="GR motif (Emery & Myers 1996; M = medium-term, S = short-term "
                     "INPEFA intervals; blank = none)", title_fontsize=10,
               bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(f"GR, GR motifs and INPEFA, {top:g}-{base:g} ft MD -- INPEFA characteristics "
                 "after Li et al. 2023, Table 2 (shading: long-term trends; thick lines: "
                 "long-term, thin: medium-term inflection points)", fontsize=12)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _annotate(ax, mat, wells, fmt, bold, diverging):
    """Write each value in its cell, like a confusion matrix."""
    finite = mat[np.isfinite(mat)]
    if diverging:
        dark = lambda v: abs(v) > 0.6 * np.abs(finite).max()  # noqa: E731
    else:
        mid = (finite.min() + finite.max()) / 2
        dark = lambda v: v < mid  # noqa: E731
    fs = 10 if len(wells) <= 4 else (8 if len(wells) <= 7 else 6.5)
    for i in range(len(wells)):
        for j in range(len(wells)):
            v = mat[i, j]
            if np.isfinite(v):
                ax.text(j, i, format(v, fmt), ha="center", va="center", fontsize=fs,
                        color="white" if dark(v) else "black",
                        fontweight="bold" if bold[i, j] else "normal")
            else:
                ax.text(j, i, "-" if i == j else "n/a", ha="center", va="center",
                        color="0.45", fontsize=fs)
    ax.set_xticks(range(len(wells)))
    ax.set_xticklabels(wells, rotation=45, ha="right")
    ax.set_yticks(range(len(wells)))
    ax.set_yticklabels(wells)
    ax.set_xticks(np.arange(len(wells) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(wells) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", lw=1.5)
    ax.tick_params(which="minor", length=0)


def plot_dtw_matrix(wells, pairs, band_ft, q_max, out_path):
    """
    Well-by-well DTW matrix, read like a confusion matrix: DTW distance
    (lower = more similar) and z-score against noise (more negative = more
    similar). Bold = q < q_max.
    """
    n = len(wells)
    idx = {w: i for i, w in enumerate(wells)}
    dist, z = np.full((n, n), np.nan), np.full((n, n), np.nan)
    bold = np.zeros((n, n), dtype=bool)
    for _, r in pairs.iterrows():
        i, j = idx[r["well_a"]], idx[r["well_b"]]
        dist[i, j] = dist[j, i] = r["dtw_distance"]
        z[i, j] = z[j, i] = r["z_vs_noise"]
        bold[i, j] = bold[j, i] = r["q"] < q_max

    fig, axes = plt.subplots(1, 2, figsize=(6.0 + 1.15 * n, 3.2 + 0.55 * n))
    im = axes[0].imshow(np.ma.masked_invalid(dist), cmap="viridis_r")
    fig.colorbar(im, ax=axes[0], fraction=0.046, label="DTW distance (RMS per sample)")
    axes[0].set_title("DTW distance\n(lower = more similar)", fontsize=11)
    _annotate(axes[0], dist, wells, ".3f", bold, diverging=False)

    zlim = np.nanmax(np.abs(z))
    im = axes[1].imshow(np.ma.masked_invalid(z), cmap="RdYlGn_r", vmin=-zlim, vmax=zlim)
    fig.colorbar(im, ax=axes[1], fraction=0.046, label="z-score vs noise of the same length")
    axes[1].set_title("Similarity vs noise\n(more negative = more similar)", fontsize=11)
    _annotate(axes[1], z, wells, "+.2f", bold, diverging=True)

    fig.suptitle(f"Well-to-well INPEFA (GR) DTW -- measured depth, shared depths only, "
                 f"band +/-{band_ft:g} ft (bold: q < {q_max:g})", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
