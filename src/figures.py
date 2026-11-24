"""Size map (Amendment 2 B10 / 2a item 1).

    python src/figures.py

figures/size_map_rho94.{pdf,png}: rejection rate against C, one panel per
estimator, one line per skewness level, rho 94, weight skew 1.0.
figures/supplement/size_map_rho<r>.{pdf,png}: the same for every other rho.
figures/supplement/weight_block_rho<r>.{pdf,png}: the weight block.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "figures"
PANELS = [("percentile", "Percentile bootstrap"), ("t", "t on Kish effective count"),
          ("two_way", "Two-way (wider SE)"), ("wild", "Wild sign-flip")]
Z = 1.959964


def size_map(cells, title, path, lines_key="skew_label", line_values=None, label_fmt="skewness {}",
             footer=None):
    line_values = line_values or [lab for lab, _, _ in core.SKEWS]
    cmap = plt.get_cmap("viridis")
    cols = {v: cmap(i / max(1, len(line_values) - 1)) for i, v in enumerate(line_values)}
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5), sharex=True, sharey=True)
    ymax = 0.1
    for ax, (est, name) in zip(axes.flat, PANELS):
        for v in line_values:
            cc = sorted([c for c in cells if c[lines_key] == v], key=lambda c: c["C"])
            xs, ys, es = [], [], []
            for c in cc:
                if est == "wild" and c["wild_cannot_reject_by_construction"]:
                    continue
                if c[f"{est}_rate"] is None or c[f"{est}_verdict_rate"] < 0.5:
                    continue
                xs.append(c["C"]); ys.append(c[f"{est}_rate"]); es.append(Z * c[f"{est}_se"])
            if xs:
                ax.errorbar(xs, ys, yerr=es, color=cols[v], marker="o", ms=3, lw=1.2, capsize=2,
                            label=label_fmt.format(v))
                ymax = max(ymax, max(np.array(ys) + np.array(es)))
        if est == "wild" and any(c["wild_cannot_reject_by_construction"] for c in cells):
            ax.annotate("C=5: cannot reject\nby construction\n(smallest p = 2/32)", xy=(5, 0.0), xytext=(5, 0.16),
                        ha="center", fontsize=7, arrowprops=dict(arrowstyle="->", lw=0.6))
        ax.axhline(0.05, ls="--", color="k", lw=0.8)
        ax.axhline(0.10, ls=":", color="k", lw=0.8)
        ax.set_title(name, fontsize=10)
        ax.set_xscale("log")
        ax.set_xticks(core.CS)
        ax.set_xticklabels([str(c) for c in core.CS], fontsize=8)
        ax.set_xlim(4.5, 56)
        ax.minorticks_off()
        ax.grid(alpha=0.25)
    for ax in axes.flat:
        ax.set_ylim(0, min(1.0, ymax * 1.05))
    for ax in axes[1]:
        ax.set_xlabel("clusters C")
    for ax in axes[:, 0]:
        ax.set_ylabel("rejection rate of a true null")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=min(5, len(lab)), fontsize=8, frameon=False)
    fig.suptitle(title, fontsize=10)
    footer = footer or ("Points with verdicts on under half the panels are not drawn (all of C=5 for the first "
                        "three: the Kish count is below 5 on every panel). Wild at C=5 is not a zero rate.")
    fig.text(0.5, 0.075, "Bars: 95% Monte Carlo interval. Dashed 0.05 nominal, dotted 0.10 failure cut. " + footer,
             ha="center", fontsize=7, wrap=True)
    fig.tight_layout(rect=(0, 0.11, 1, 0.96))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(path) + ".pdf")
    fig.savefig(str(path) + ".png", dpi=160)
    plt.close(fig)


def main():
    cells = json.loads((RES / "cells.json").read_text())["cells"]
    main_cells = [c for c in cells if c["block"] == "main"]
    for rho in core.RHOS:
        cc = [c for c in main_cells if c["rho"] == rho]
        r = f"{rho:g}"
        rname = r.replace(".", "p")
        extra = " (same cluster-effect SD as the note's 0.42 cell)" if rho == 94.0 else ""
        title = (f"Size of four interval methods, true effect zero: rho = {r}{extra}\n"
                 f"weight skew 1.0, 12 dates x 12 rows, 600 panels per point")
        path = FIG / "size_map_rho94" if rho == 94.0 else FIG / "supplement" / f"size_map_rho{rname}"
        size_map(cc, title, path)
    wb = [c for c in cells if c["block"] == "weight"]
    for rho in core.WEIGHT_BLOCK["rhos"]:
        for ws in core.WEIGHT_BLOCK["weight_skews"]:
            cc = [c for c in wb if c["rho"] == rho and c["weight_skew"] == ws]
            size_map(cc, f"Weight block: weight skew {ws:g}, rho = {rho:g}",
                     FIG / "supplement" / f"weight_block_ws{ws:g}_rho{rho:g}".replace(".", "p"),
                     line_values=core.WEIGHT_BLOCK["skew_labels"],
                     footer=("Points with verdicts on under half the panels are not drawn; at high weight skew the "
                             "abstention rule withholds most verdicts, see verdict rates in results/cells.csv."))
    print("figures written")


if __name__ == "__main__":
    main()
