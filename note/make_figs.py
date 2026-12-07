"""Three figures that replace tables in the note, from committed result files only.

    python note/make_figs.py

fig3_mechanism.pdf  each panel of two failing cells: |sample skewness| of the cluster means against the t
                    statistic over its 5 percent critical value, coloured by whether any cluster drew U_c > sigma
                    (replayed from the sweep's seeds, as in the Amendment 4 mechanism test).
fig0_heatmap.pdf    the t interval's rejection rate over rho x skewness at C = 8, 20 and 50, failing cells
                    outlined, and a fourth panel placing the real panels on the same grid.
fig4_repair.pdf     mean null rate against mean power at -3s for each alternative (Amendment 8 cluster score bootstrap included), one path per method from C = 8 to 50.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "note"))
import amendment4 as a4  # noqa: E402
import core  # noqa: E402

RES = ROOT / "results"
FIG = ROOT / "note" / "figs"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 9, "axes.titlesize": 9.5,
                     "axes.labelsize": 9, "legend.fontsize": 8})
TAIL, NONE = "#b8b8b8", "#c0392b"


def cells():
    return json.loads((RES / "cells.json").read_text())["cells"]


def mech_points(cid):
    cell = a4.cells()[cid]
    with np.load(RES / "reps" / f"cell_{cid}.npz") as f:
        m, W, t_av, t_rj, point, s1 = (f[k] for k in ("cluster_means", "cluster_weights", "t_avail", "t_reject",
                                                       "point", "s1_abs_skew"))
    C, sig = cell["C"], cell["sigma"]
    tail = np.zeros(len(m), bool)
    for r in range(len(m)):
        rng = np.random.default_rng(np.random.SeedSequence([core.BASE_SEED, cid, r]))
        rng.standard_normal(core.N_DATES)
        tail[r] = (np.log(rng.lognormal(0.0, sig, C)) / sig > sig).any()
    se = a4.cr1_se(m, W)
    ke = a4.kish(W)
    crit = np.array([core.t_crit_95(max(1, int(math.floor(k))) - 1) for k in ke])
    z = point / se / crit
    av, rj = a4.note_t_reject(point, se, W)
    assert np.array_equal(av, t_av) and np.array_equal(rj, t_rj)
    return s1[t_av], z[t_av], tail[t_av], a4.thresholds()[C]


def fig_mechanism():
    cc = cells()
    pick = [next(c for c in cc if c["block"] == "main" and c["rho"] == 94.0 and c["C"] == 13 and c["skew_label"] == s)
            for s in ("11.16", "414.36")]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.2), sharey=True)
    for ax, c in zip(axes, pick):
        x, y, tail, thr = mech_points(c["cell_id"])
        ax.scatter(x[tail], y[tail], s=7, c=TAIL, lw=0, label="drew a tail cluster")
        ax.scatter(x[~tail], y[~tail], s=8, c=NONE, lw=0, label="drew none")
        ax.axvline(thr, color="k", lw=0.8, ls="--")
        for h in (-1, 1):
            ax.axhline(h, color="k", lw=0.8, ls=":")
        let, wh = x <= thr, x > thr
        rej = np.abs(y) > 1
        ax.text(0.03, 0.97, f"let through:\nrejects {rej[let].mean():.0%}", transform=ax.transAxes, va="top", fontsize=7.5)
        ax.text(0.97, 0.97, f"withheld:\nrejects {rej[wh].mean():.0%}", transform=ax.transAxes, va="top", ha="right", fontsize=7.5)
        ax.set_title(f"skewness {float(c['skew_label']):g}, $C=13$, $\\rho=94$")
        ax.set_xlabel("|sample skewness| of the cluster means")
        ax.set_xlim(0, (13 - 2) * 12 / 13 ** 1.5 + 0.1)
        ax.grid(alpha=0.2, lw=0.5)
    axes[0].set_ylabel("$t$ statistic / its 5% critical value")
    axes[0].set_ylim(-6, 3)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, frameon=False, markerscale=2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIG / "fig3_mechanism.pdf")
    plt.close(fig)


def fig_heatmap():
    """Three heatmaps of the t rate (C = 8, 20, 50) and a fourth panel that places the real panels on the same grid."""
    cc = [c for c in cells() if c["block"] == "main"]
    fail = set(json.loads((RES / "failing_cells.json").read_text())["primary_0.10"])
    skews = [lab for lab, _, _ in core.SKEWS]
    rhos = core.RHOS
    an = json.loads((RES / "anchor.json").read_text())
    ret = json.loads((RES / "amendment6" / "r1.json").read_text())["returns"]["panel"]
    lr = np.log(rhos)
    ypos = lambda r: float(np.clip(np.interp(math.log(r), lr, np.arange(len(rhos)), left=-0.5), -0.75, 5))  # noqa: E731
    marks = [("1", 2 - 0.3, ypos(an["bybit_perp"]["rho"]), "Bybit perpetual markouts"),
             ("2", 2 + 0.3, ypos(an["binance_um"]["rho"]), "Binance USD-M markouts"),
             ("3", 0, ypos(an["hyperliquid"]["rho"]), "Hyperliquid markouts"),
             ("4", skews.index("6"), ypos(an["fills"]["rho"]), "daily fill counts"),
             ("5", skews.index("2"), ypos(ret["rho"]) if ret["rho"] >= 0.5 else -0.75, "daily returns ($\\rho$ below grid)")]
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 6.0), layout="constrained")
    axes = axes.ravel()
    anyfail = set()
    for ax, C in zip(axes[:3], (8, 20, 50)):
        g = np.full((len(rhos), len(skews)), np.nan)
        for c in cc:
            if c["C"] == C:
                g[rhos.index(c["rho"]), skews.index(c["skew_label"])] = c["t_rate"]
        im = ax.imshow(g, origin="lower", cmap="magma_r", vmin=0, vmax=0.45, aspect="auto")
        for c in cc:
            if c["cell_id"] in fail:
                anyfail.add((skews.index(c["skew_label"]), rhos.index(c["rho"])))
            if c["C"] == C and c["cell_id"] in fail:
                ax.add_patch(Rectangle((skews.index(c["skew_label"]) - 0.5, rhos.index(c["rho"]) - 0.5), 1, 1,
                                       fill=False, ec="#1f77b4", lw=1.3))
        for i in range(len(rhos)):
            for j in range(len(skews)):
                v = g[i, j]
                ax.text(j, i, f"{v:.2f}"[1:], ha="center", va="center", fontsize=6.5,
                        color="white" if v > 0.25 else "black")
        ax.set_title(f"$t$ rejection rate, $C={C}$")
    ax = axes[3]
    ax.set_xlim(-0.5, len(skews) - 0.5)
    for j, i in anyfail:
        ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, color="#1f77b4", alpha=0.15, lw=0))
    for k in range(len(skews) + 1):
        ax.axvline(k - 0.5, color="0.85", lw=0.5)
    for k in range(len(rhos) + 1):
        ax.axhline(k - 0.5, color="0.85", lw=0.5)
    for lab, x, y, _ in marks:
        ax.plot(x, y, "o", ms=10, mfc="white", mec="k", mew=0.9, clip_on=False)
        ax.text(x, y, lab, ha="center", va="center", fontsize=7.5, clip_on=False)
    key = "\n".join(f"{lab}  {name}" for lab, _, _, name in marks)
    ax.text(0.98, 0.12, key, transform=ax.transAxes, ha="right", va="bottom", multialignment="left", fontsize=6.8,
            bbox=dict(fc="white", ec="0.7", lw=0.5, pad=2.5))
    ax.set_title("real panels (shaded: fails at some $C$)")
    for ax in axes:
        ax.set_xticks(range(len(skews)))
        ax.set_xticklabels([f"{float(s):g}" for s in skews], fontsize=7.5, rotation=90)
        ax.set_ylim(-0.95 if ax is axes[3] else -0.5, len(rhos) - 0.5)
        ax.set_yticks(range(len(rhos)))
        ax.set_yticklabels([f"{r:g}" for r in rhos])
    fig.supxlabel("population skewness of the cluster effects", fontsize=9)
    for ax in axes[::2]:
        ax.set_ylabel(r"scale $\rho$")
    cb = fig.colorbar(im, ax=axes[:3], fraction=0.04, pad=0.02, shrink=0.8)
    cb.set_label("$t$ rejection rate of a true null", fontsize=8)
    fig.savefig(FIG / "fig0_heatmap.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_repair():
    """One path per method through the cluster counts, skewness 4 to 11.16: mean null rate against mean power at -3s."""
    t3 = json.loads((RES / "amendment4" / "t3.json").read_text())["cells"]
    x1 = {r["cell_id"]: r for r in json.loads((RES / "amendment5" / "x1.json").read_text())["cells"]}
    fc = set(json.loads((RES / "failing_cells.json").read_text())["primary_0.10"])
    F = [dict(r, **x1[r["cell_id"]]) for r in t3 if r["cell_id"] in fc and r["skew_label"] != "414.36"]
    names = [("note_t", "$t$ (CR1, CR2-BM, CR3 and Webb lie close to it)", "0.45"), ("wild_mammen", "Wild, Mammen", "#1f77b4"),
             ("pct_t", "Percentile-$t$", "#ff7f0e"), ("johnson", "Johnson, unweighted", "#2ca02c"),
             ("johnson_w", "Johnson, weighted", "#9467bd")]
    k8 = {r["cell_id"]: r for r in json.loads((RES / "amendment8" / "k.json").read_text())["cells"]}
    F = [dict(r, **{f"csb_{a}": k8[r["cell_id"]][f"csb_{a}"] for a in ("null", "plus", "minus")}) for r in F]
    names.append(("csb", "Cluster score bootstrap (tested afterwards)", "#d62728"))
    Cs = sorted({r["C"] for r in F})
    fig, ax = plt.subplots(figsize=(5.6, 3.9))
    ax.add_patch(Rectangle((0, 0.5), 0.10, 0.52, color="#2ca02c", alpha=0.08, lw=0))
    ax.axvline(0.10, color="k", lw=0.8, ls="--")
    ax.axhline(0.50, color="k", lw=0.8, ls="--")
    for k, name, col in names:
        xs, ys = [], []
        for C in Cs:
            rs = [r for r in F if r["C"] == C and r.get(f"{k}_null") is not None and r.get(f"{k}_minus") is not None]
            xs.append(np.mean([r[f"{k}_null"] for r in rs]))
            ys.append(np.mean([r[f"{k}_minus"] for r in rs]))
        ax.plot(xs, ys, "-o", color=col, ms=3, lw=1.0, label=name)
        ax.plot(xs[0], ys[0], "s", ms=6.5, mfc="white", mec=col, mew=1.3)
        ax.plot(xs[-1], ys[-1], "^", ms=7, color=col)
        print(k, [(C, round(x, 3), round(y, 3)) for C, x, y in zip(Cs, xs, ys)])
    h, lab = ax.get_legend_handles_labels()
    h += [plt.Line2D([], [], ls="", marker="s", ms=6.5, mfc="white", mec="k"), plt.Line2D([], [], ls="", marker="^", ms=7, color="k")]
    lab += ["$C=8$ (start of each path)", "$C=50$ (end of each path)"]
    ax.legend(h, lab, loc="lower right", frameon=False, fontsize=7)
    ax.set_xlim(-0.005, 0.25)
    ax.set_ylim(-0.03, 1.0)
    ax.set_xlabel("mean rejection rate of a true null")
    ax.set_ylabel("mean power against $-3s$ (opposite the tail)")
    ax.text(0.003, 0.985, "repair region", fontsize=7, color="#2ca02c", va="top")
    ax.grid(alpha=0.2, lw=0.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig4_repair.pdf")
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    fig_mechanism()
    fig_heatmap()
    fig_repair()
