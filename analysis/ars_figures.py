# -*- coding: utf-8 -*-
"""ars_figures.py - vector-PDF figures for the ARS revision toolkit.

Colour-blind-safe: Okabe-Ito for categories, cividis for continuous scales, with
redundant marker / line-style / hatch coding. Heatmaps use pcolormesh (vector, no raster).
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 8, "axes.titlesize": 8,
                     "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "savefig.bbox": "tight"})

OKABE = ["#E69F00", "#56B4E9", "#009E73", "#0072B2", "#D55E00", "#CC79A7", "#F0E442", "#000000"]
SEV_MARK = {"LOW": "o", "MEDIUM": "s", "HIGH": "^"}
SEV_LS = {"LOW": ":", "MEDIUM": "--", "HIGH": "-"}
CMAP = "cividis"


def cond_colours(conditions):
    return {c: OKABE[i % 7] for i, c in enumerate(conditions)}


def _footer(fig, status, extra):
    """Place the status line below the lowest drawn element (tight bounding box)."""
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    y = bb.y0 / fig.get_figheight() - 0.15 / fig.get_figheight()
    fig.text(0.5, y, f"{status}  |  {extra}", ha="center", va="top", fontsize=6, style="italic")


def _vector_cbar(cb):
    """Matplotlib rasterises colour bars with >= 50 levels; keep them vector."""
    if cb.solids is not None:
        cb.solids.set_rasterized(False)
        cb.solids.set_edgecolor("face")


def _meta(title, status):
    return {"Title": title, "Subject": status, "Keywords": status, "Creator": "ars_revision_tools"}


def save(fig, path, title, status, extra):
    _footer(fig, status, extra)
    fig.savefig(path, metadata=_meta(title, status))
    plt.close(fig)


def f2_scatter(cells, info, P, C, pre, post, limit, path, status, extra, ref):
    """ECE vs accuracy; arrow from the pre stage to the post stage for every cell.
    cells: list of names; info[cell] = (condition, severity); P[(cell, stage, metric)] point,
    C[...] = (lo, hi)."""
    conds = [c for c in dict.fromkeys(info[x][0] for x in cells) if c != info[ref][0]]
    col = cond_colours(conds)
    fig, ax = plt.subplots(figsize=(5.2, 3.9))
    for cell in cells:
        cond, sev = info[cell]
        is_ref = cell == ref
        colr = "#000000" if is_ref else col[cond]
        mk = "*" if is_ref else SEV_MARK.get(sev, "D")
        x = P[(cell, "decision", "acc")]
        y0, y1 = P[(cell, pre, "ece")], P[(cell, post, "ece")]
        xl, xh = C[(cell, "decision", "acc")][:2]
        yl, yh = C[(cell, post, "ece")][:2]
        ax.annotate("", xy=(x, y1), xytext=(x, y0),
                    arrowprops=dict(arrowstyle="-|>", color=colr, lw=0.8, alpha=0.8, shrinkA=3, shrinkB=3))
        ax.errorbar([x], [y1], xerr=[[x - xl], [xh - x]], yerr=[[y1 - yl], [yh - y1]], fmt="none",
                    ecolor=colr, elinewidth=0.5, alpha=0.5, capsize=0)
        ax.scatter([x], [y0], marker=mk, s=40 if is_ref else 26, facecolors="white", edgecolors=colr, lw=0.9,
                   zorder=3)
        ax.scatter([x], [y1], marker=mk, s=40 if is_ref else 26, color=colr, edgecolors="black", lw=0.3, zorder=4)
    ax.axhline(limit, color="#555555", ls="--", lw=0.8)
    ax.text(0.01, limit, f" ECE = {limit:.2f}", transform=ax.get_yaxis_transform(), va="bottom", fontsize=7,
            color="#555555")
    ax.set_xlabel("Accuracy (argmax; identical at every temperature)")
    ax.set_ylabel("ECE (15 equal-width bins)")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(bottom=0)
    h = [Line2D([], [], color=col[c], lw=2, label=c.replace("_", " ")) for c in conds]
    h += [Line2D([], [], color="black", marker="*", ls="", ms=7, label=ref)]
    h += [Line2D([], [], color="grey", marker=SEV_MARK[s], ls="", label=s) for s in SEV_MARK]
    h += [Line2D([], [], color="grey", marker="o", mfc="white", ls="", label=f"{pre} (hollow)"),
          Line2D([], [], color="grey", marker="o", ls="", label=f"{post} (filled)")]
    ax.legend(handles=h, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    ax.set_title(f"ECE against accuracy, {pre} to {post}; bars = 95 % cluster-bootstrap CI of the {post} point")
    save(fig, path, "F2 ECE vs accuracy", status, extra)


def f8_reliability(cells, stages, bins, ece_pt, n_bins, path, status, extra):
    """bins[(cell, stage)] = (count, mean_conf, acc). One page per stage, one panel pair per cell."""
    edges = np.linspace(0, 1, n_bins + 1)
    w = 1.0 / n_bins
    ncol = 4
    nrow = int(np.ceil(len(cells) / ncol))
    with PdfPages(path, metadata=_meta("F8 reliability diagrams", status)) as pdf:
        for stage, Tval in stages:
            fig = plt.figure(figsize=(8.3, 2.9 * nrow))
            outer = fig.add_gridspec(nrow, ncol, hspace=0.42, wspace=0.30)
            for i, cell in enumerate(cells):
                r, c = divmod(i, ncol)
                inner = outer[r, c].subgridspec(2, 1, height_ratios=[3, 1], hspace=0.08)
                a1 = fig.add_subplot(inner[0])
                a2 = fig.add_subplot(inner[1], sharex=a1)
                cnt, mc, acc = bins[(cell, stage)]
                ok = cnt > 0
                a1.bar(edges[:-1][ok], acc[ok], width=w, align="edge", color="#0072B2", edgecolor="black",
                       lw=0.3, label="accuracy")
                a1.scatter((edges[:-1] + w / 2)[ok], mc[ok], marker="_", color="#D55E00", s=30, lw=1.2, zorder=3,
                           label="mean confidence")
                a1.plot([0, 1], [0, 1], ls="--", color="#555555", lw=0.6)
                a1.set_xlim(0, 1)
                a1.set_ylim(0, 1)
                a1.set_title(f"{cell}, ECE {ece_pt[(cell, stage)]:.3f}", pad=2, fontsize=7)
                a1.tick_params(labelbottom=False)
                a2.bar(edges[:-1], cnt, width=w, align="edge", color="#999999", edgecolor="black", lw=0.3)
                for x, n in zip(edges[:-1] + w / 2, cnt):
                    if n:
                        a2.text(x, n, f"{int(n)}", ha="center", va="bottom", fontsize=4.5)
                a2.set_ylim(0, max(cnt.max() * 1.35, 1))
                if c == 0:
                    a1.set_ylabel("accuracy")
                    a2.set_ylabel("count")
                a2.set_xlabel("confidence", labelpad=1)
                if i == 0:
                    fig.legend(*a1.get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False,
                               bbox_to_anchor=(0.5, 0.95))
            fig.suptitle(f"Reliability diagrams, stage {stage} (T = {Tval:.4f}); bars: accuracy per bin, "
                         f"orange ticks: mean confidence, grey: clips per bin", y=1.0)
            _footer(fig, status, extra)
            pdf.savefig(fig)
            plt.close(fig)


def _annot_colour(v):
    return "white" if (np.isfinite(v) and v < 0.55) else "black"


def f6_heatmap(classes, conds, rec, lo, hi, n, path, status, extra, title, ref_rec=None, ref_name="clean"):
    """rec/lo/hi: arrays (n_classes, n_conds); n: clips per class (n_classes,); ref_rec: reference recall."""
    fig, ax = plt.subplots(figsize=(1.25 * len(conds) + 2.6, 0.42 * len(classes) + 1.2))
    m = np.ma.masked_invalid(rec)
    cmap = plt.get_cmap(CMAP).copy()
    cmap.set_bad("#DDDDDD")
    pc = ax.pcolormesh(np.arange(len(conds) + 1), np.arange(len(classes) + 1), m, cmap=cmap, vmin=0, vmax=1,
                       edgecolors="white", linewidth=0.5)
    for i in range(len(classes)):
        for j in range(len(conds)):
            v = rec[i, j]
            if np.isfinite(v):
                s = f"{v:.2f}\n[{lo[i, j]:.2f}, {hi[i, j]:.2f}]"
            else:
                s = "n = 0"
                ax.add_patch(Rectangle((j, i), 1, 1, fill=False, hatch="///", edgecolor="#999999", lw=0))
            ax.text(j + 0.5, i + 0.5, s, ha="center", va="center", fontsize=5.5, color=_annot_colour(v))
    ax.set_xticks(np.arange(len(conds)) + 0.5)
    ax.set_xticklabels([c.replace("_", " ") for c in conds])
    ax.set_yticks(np.arange(len(classes)) + 0.5)
    if ref_rec is None:
        ax.set_yticklabels([f"{c} (n = {int(k)})" for c, k in zip(classes, n)])
    else:
        ax.set_yticklabels([f"{c} (n = {int(k)}; {ref_name} " + (f"{v:.2f})" if np.isfinite(v) else "n/a)")
                            for c, k, v in zip(classes, n, ref_rec)])
    ax.invert_yaxis()
    cb = fig.colorbar(pc, ax=ax, fraction=0.04, pad=0.02)
    _vector_cbar(cb)
    cb.set_label("recall (point); text: point [95 % cluster-bootstrap CI]")
    ax.set_title(title)
    save(fig, path, "F6 per-class recall heatmap", status, extra)


def f5_confusion(panels, classes, path, status, extra):
    """panels: list of (title, cm[K, K] counts)."""
    K = len(classes)
    ncol = 3
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(11.0, 4.8 * nrow), squeeze=False,
                            gridspec_kw={"wspace": 0.22, "hspace": 0.75})
    pc = None
    for i, (title, cm) in enumerate(panels):
        ax = axs[divmod(i, ncol)]
        rs = cm.sum(1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            rn = np.where(rs > 0, cm / rs, np.nan)
        cmap = plt.get_cmap(CMAP).copy()
        cmap.set_bad("#DDDDDD")
        pc = ax.pcolormesh(np.arange(K + 1), np.arange(K + 1), np.ma.masked_invalid(rn), cmap=cmap, vmin=0, vmax=1,
                           edgecolors="white", linewidth=0.3)
        for r in range(K):
            for c in range(K):
                if cm[r, c]:
                    ax.text(c + 0.5, r + 0.5, str(int(cm[r, c])), ha="center", va="center", fontsize=5,
                            color=_annot_colour(rn[r, c]))
        ax.set_xticks(np.arange(K) + 0.5)
        ax.set_yticks(np.arange(K) + 0.5)
        ax.set_xticklabels(classes, rotation=90, fontsize=5.5)
        if i % ncol == 0:
            ax.set_yticklabels([f"{c} ({int(s)})" for c, s in zip(classes, rs[:, 0])], fontsize=5.5)
        else:
            ax.set_yticklabels([f"({int(s)})" for s in rs[:, 0]], fontsize=5.5)
        ax.invert_yaxis()
        ax.set_aspect("equal")
        ax.set_title(title)
        ax.set_xlabel("predicted (argmax)")
        if i % ncol == 0:
            ax.set_ylabel("true (clips)")
    for j in range(len(panels), nrow * ncol):
        axs[divmod(j, ncol)].axis("off")
    assert pc is not None
    cb = fig.colorbar(pc, ax=axs.ravel().tolist(), fraction=0.02, pad=0.01)
    _vector_cbar(cb)
    cb.set_label("row-normalised fraction (recall on the diagonal); numbers: clip counts")
    save(fig, path, "F5 confusion matrices", status, extra)


def f5_error_direction(cells, counts, rates, path, status, extra):
    """counts[cell] = (missed, false_alarm, wrong_type); rates[cell] = {'far': (pt, lo, hi), 'mir': (...)}."""
    x = np.arange(len(cells))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.6, 5.2), sharex=True)
    parts = [("missed incident (incident -> negative)", "#D55E00", "///"),
             ("false alarm (negative -> incident)", "#0072B2", ".."),
             ("wrong incident type", "#E69F00", "")]
    bottom = np.zeros(len(cells))
    for k, (lab, colr, hatch) in enumerate(parts):
        v = np.array([counts[c][k] for c in cells], dtype=float)
        a1.bar(x, v, bottom=bottom, color=colr, hatch=hatch, edgecolor="black", lw=0.3, label=lab)
        bottom += v
    a1.set_ylabel("errors (clips)")
    a1.legend(frameon=False, loc="upper left")
    a1.set_title("Direction of errors per cell (argmax decision; identical at every temperature)")
    for key, lab, colr, mk, off in (("far", "false-alarm rate (negatives predicted as an incident)", "#0072B2", "o",
                                     -0.12),
                                    ("mir", "missed-incident rate (incidents predicted negative)", "#D55E00", "s",
                                     0.12)):
        pt = np.array([rates[c][key][0] for c in cells])
        lo = np.array([rates[c][key][1] for c in cells])
        hi = np.array([rates[c][key][2] for c in cells])
        a2.errorbar(x + off, pt, yerr=[pt - lo, hi - pt], fmt=mk, color=colr, ms=4, capsize=1.5, lw=0.8, label=lab)
    a2.set_ylim(-0.02, 1.02)
    a2.set_ylabel("rate, 95 % CI")
    a2.legend(frameon=False, loc="upper left")
    a2.set_xticks(x)
    a2.set_xticklabels(cells, rotation=60, ha="right")
    save(fig, path, "F5 error direction", status, extra)


def o3_risk_coverage(conds, sevs, ref, curves, aurc, stages, path, status, extra):
    """curves[(cell, stage)] = risk array (coverage k/n); cell names <cond>_<sev>."""
    pal = ["#56B4E9", "#E69F00", "#D55E00", "#CC79A7", "#009E73"]
    sev_col = {s: pal[i % len(pal)] for i, s in enumerate(sevs)}
    with PdfPages(path, metadata=_meta("O3 risk-coverage curves", status)) as pdf:
        for stage, Tval in stages:
            ncol = 3
            nrow = int(np.ceil((len(conds) + 1) / ncol))
            fig, axs = plt.subplots(nrow, ncol, figsize=(8.3, 2.7 * nrow), squeeze=False, sharey=True)
            for i, cond in enumerate(conds):
                ax = axs[divmod(i, ncol)]
                r = curves[(ref, stage)]
                ax.plot(np.arange(1, len(r) + 1) / len(r), r, color="black", lw=1.0,
                        label=f"{ref} (AURC {aurc[(ref, stage)]:.3f})")
                for s in sevs:
                    cell = f"{cond}_{s}"
                    if (cell, stage) not in curves:
                        continue
                    r = curves[(cell, stage)]
                    ax.plot(np.arange(1, len(r) + 1) / len(r), r, color=sev_col[s], ls=SEV_LS.get(s, "-"), lw=1.1,
                            label=f"{s} (AURC {aurc[(cell, stage)]:.3f})")
                ax.set_title(cond.replace("_", " "))
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1)
                ax.legend(frameon=False, fontsize=5.5, loc="upper left")
                ax.set_xlabel("coverage")
                if i % ncol == 0:
                    ax.set_ylabel("selective risk (error rate)")
            for j in range(len(conds), nrow * ncol):
                axs[divmod(j, ncol)].axis("off")
            fig.suptitle(f"Risk-coverage, confidence = max softmax at stage {stage} (T = {Tval:.4f}); "
                         "clips kept in decreasing confidence", y=1.0)
            fig.tight_layout()
            _footer(fig, status, extra)
            pdf.savefig(fig)
            plt.close(fig)
