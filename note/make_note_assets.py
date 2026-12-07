"""Figures and tables for the note, rendered from the committed result files only.

    python note/make_note_assets.py

Reads results/cells.json, results/shape_table.json, results/failing_cells.json,
results/exploratory_influence.json (Amendment 3, for tab_screens.tex only),
results/thresholds.json and results/reps/*.npz. Writes note/figs/*.pdf and
note/tables/*.tex. Nothing here is simulated; every number comes from the files.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import core  # noqa: E402

RES = ROOT / "results"
FIG = ROOT / "note" / "figs"
TAB = ROOT / "note" / "tables"
Z = 1.959964
METHODS = [("percentile", "Percentile bootstrap"), ("t", r"$t$ on the Kish count"),
           ("two_way", "Two-way"), ("wild", "Wild sign-flip")]

plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 9, "axes.titlesize": 9.5,
                     "axes.labelsize": 9, "legend.fontsize": 8})


def load():
    cells = json.loads((RES / "cells.json").read_text())["cells"]
    shape = json.loads((RES / "shape_table.json").read_text())
    failing = json.loads((RES / "failing_cells.json").read_text())
    thr = json.loads((RES / "thresholds.json").read_text())
    return cells, shape, failing, thr


def fig_size_map(cells):
    cc = [c for c in cells if c["block"] == "main" and c["rho"] == 94.0]
    labels = [lab for lab, _, _ in core.SKEWS]
    cmap = plt.get_cmap("viridis")
    cols = {v: cmap(i / (len(labels) - 1)) for i, v in enumerate(labels)}
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 3.3), sharex=True, sharey=True)
    for ax, (est, name) in zip(axes.flat, [m for m in METHODS if m[0] != "two_way"]):
        for v in labels:
            rows = sorted([c for c in cc if c["skew_label"] == v], key=lambda c: c["C"])
            xs, ys, es = [], [], []
            for c in rows:
                if est == "wild" and c["wild_cannot_reject_by_construction"]:
                    continue
                if c[f"{est}_rate"] is None or c[f"{est}_verdict_rate"] < 0.5:
                    continue
                xs.append(c["C"]); ys.append(c[f"{est}_rate"]); es.append(Z * c[f"{est}_se"])
            ax.errorbar(xs, ys, yerr=es, color=cols[v], marker="o", ms=2.5, lw=1.0, capsize=1.5,
                        elinewidth=0.7, label=f"{float(v):g}")
        ax.axhline(0.05, ls="--", color="k", lw=0.7)
        ax.axhline(0.10, ls=":", color="k", lw=0.7)
        ax.set_title(name)
        ax.set_xscale("log")
        ax.set_xticks(core.CS)
        ax.set_xticklabels(["" if c == 11 else str(c) for c in core.CS], fontsize=7.5)
        ax.set_xlim(4.5, 56)
        ax.minorticks_off()
        ax.set_ylim(0, 0.52)
        ax.grid(alpha=0.2, lw=0.5)
    axes[2].annotate("$C=5$: cannot\nreject (min $p=2/32$)", xy=(5, 0.0), xytext=(5.25, 0.27),
                        fontsize=7, ha="left", arrowprops=dict(arrowstyle="->", lw=0.5))
    for ax in axes:
        ax.set_xlabel("clusters $C$ (log scale)")
    axes[0].set_ylabel("rejection rate of a true null")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=9, frameon=False, title="population skewness of the cluster effects",
               title_fontsize=8, handlelength=1.2, columnspacing=0.9)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig1_size_map_rho94.pdf")
    plt.close(fig)


def mechanism_by_C(cells, failing, thr):
    """t rejection rate among panels S1 withholds and among those it lets through, per C, pooled."""
    by_id = {c["cell_id"]: c for c in cells}
    out = {}
    for cid in failing["primary_0.10"]:
        c = by_id[cid]
        t = thr["thresholds"][str(c["C"])]["s1_abs_skew"]["threshold"]
        with np.load(RES / "reps" / f"cell_{cid}.npz") as f:
            wh = f["s1_abs_skew"] > t
            av, rj = f["t_avail"], f["t_reject"]
        o = out.setdefault(c["C"], dict(wh_n=0, wh_k=0, lt_n=0, lt_k=0))
        o["wh_n"] += int((wh & av).sum()); o["wh_k"] += int((wh & av & rj).sum())
        o["lt_n"] += int((~wh & av).sum()); o["lt_k"] += int((~wh & av & rj).sum())
    return dict(sorted(out.items()))


def fig_part2(shape, mech):
    det = shape["detection"]["primary_0.10"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 3.2))
    names = {"s1_abs_skew": "S1 |skewness|", "s2_max_median": "S2 max/median",
             "s3_median_side": "S3 median-side share", "s4_heavy_weight": "S4 heavy-side weight"}
    marks = {"s1_abs_skew": "o", "s2_max_median": "s", "s3_median_side": "^", "s4_heavy_weight": "x"}
    for s in core.STATS:
        by = det[s]["by"]["C"]
        xs = sorted(int(k) for k in by)
        a.errorbar(xs, [by[str(x)]["detection"] for x in xs], yerr=[Z * by[str(x)]["se"] for x in xs],
                   marker=marks[s], ms=3, lw=1.0, capsize=1.5, label=names[s], color="k" if s == "s1_abs_skew" else None)
    a.axhline(0.80, ls="--", color="k", lw=0.7)
    a.set_ylim(0, 1.05)
    a.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    a.set_title("(a) Detection in failing cells, by $C$")
    a.set_ylabel("share of panels withheld")
    b.set_title("(b) $t$ false rejections, failing cells, S1")
    xs = list(mech)
    for key, lab, m in (("wh", "panels S1 withholds", "o"), ("lt", "panels S1 lets through", "s")):
        p = np.array([mech[x][f"{key}_k"] / mech[x][f"{key}_n"] for x in xs])
        n = np.array([mech[x][f"{key}_n"] for x in xs])
        b.errorbar(xs, p, yerr=Z * np.sqrt(p * (1 - p) / n), marker=m, ms=3, lw=1.0, capsize=1.5, label=lab,
                   color="k" if key == "wh" else "0.55")
    b.axhline(0.05, ls="--", color="k", lw=0.7)
    b.set_ylim(0, 0.6)
    b.set_ylabel("$t$ rejection rate of a true null")
    for ax in (a, b):
        ax.set_xscale("log")
        ax.set_xticks([8, 11, 13, 20, 30, 50])
        ax.set_xticklabels(["8", "", "13", "20", "30", "50"])
        ax.minorticks_off()
        ax.set_xlabel("clusters $C$ (log scale)")
        ax.grid(alpha=0.2, lw=0.5)
        ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.24))
    fig.tight_layout()
    fig.savefig(FIG / "fig2_part2.pdf")
    plt.close(fig)


def f3(x):
    return "--" if x is None else f"{x:.3f}"


def tab_size(cells):
    cc = {(c["skew_label"], c["C"]): c for c in cells if c["block"] == "main" and c["rho"] == 94.0}
    lines = []
    for sk in ["0", "4", "11.16", "414.36"]:
        lines.append(r"\multicolumn{5}{l}{\emph{population skewness " + sk + r"}}\\")
        for C in [8, 13, 20, 50]:
            c = cc[(sk, C)]
            vals = " & ".join(f"{c[f'{e}_rate']:.3f}" for e, _ in METHODS if e != "two_way")
            lines.append(f"\\quad $C={C}$ & {vals} & {c['t_verdict_rate']:.2f}\\\\")
    (TAB / "tab_size.tex").write_text("\n".join(lines) + "\n")


def tab_failing(cells, failing):
    ids = set(failing["primary_0.10"])
    main = [c for c in cells if c["block"] == "main"]
    skews = [lab for lab, _, _ in core.SKEWS]
    lines = []
    for rho in core.RHOS:
        row = [str(sum(1 for c in main if c["rho"] == rho and c["skew_label"] == s and c["cell_id"] in ids))
               for s in skews]
        lines.append(f"{rho:g} & " + " & ".join(row) + f" & {sum(int(x) for x in row)}\\\\")
    (TAB / "tab_failing.tex").write_text("\n".join(lines) + "\n")


def tab_shape(shape, thr):
    det, fw = shape["detection"], shape["false_withhold"]
    names = {"s1_abs_skew": r"S1 $|$sample skewness$|$", "s2_max_median": "S2 max / median abs.\\ deviation",
             "s3_median_side": "S3 median-side share", "s4_heavy_weight": "S4 heavy-side weight share"}
    lines, s4 = [], []
    for s in core.STATS:
        d = det["primary_0.10"][s]
        by = d["by"]["skew_label"]
        sk = " & ".join(f3(by[k]["detection"]) for k in ["4", "6", "8", "11.16", "414.36"])
        th = f"{thr['thresholds']['13'][s]['threshold']:.2f}"
        bar = "yes" if d["meets_spec_bar"] else "no"
        (s4 if s == "s4_heavy_weight" else lines).append(
            f"{names[s]} & {th} & {fw[s]['main']['rate']:.3f} & {d['detection']:.3f} ({d['detection_se']:.3f}) & {sk} & {bar}\\\\")
    (TAB / "tab_shape.tex").write_text("\n".join(lines) + "\n")
    (TAB / "tab_shape_s4.tex").write_text("\n".join(s4) + "\n")
    lines = []
    for s in core.STATS:
        lines.append(f"{names[s]} & " + " & ".join(f"{thr['thresholds'][str(C)][s]['threshold']:.3f}"
                                                  for C in core.CS) + r"\\")
    (TAB / "tab_thresholds.tex").write_text("\n".join(lines) + "\n")


def tab_screens(shape, mech):
    """S1 (pre-specified) next to the two exploratory influence screens (Amendment 3)."""
    ex = json.loads((RES / "exploratory_influence.json").read_text())
    d1 = shape["detection"]["primary_0.10"]["s1_abs_skew"]
    wn = sum(m["wh_n"] for m in mech.values()); wk = sum(m["wh_k"] for m in mech.values())
    ln = sum(m["lt_n"] for m in mech.values()); lk = sum(m["lt_k"] for m in mech.values())
    rows = [(r"S1 $|$sample skewness$|$ (pre-specified)", shape["false_withhold"]["s1_abs_skew"]["main"]["rate"],
             d1["detection"], wn, wk, ln, lk)]
    for s, name in (("e1a_max_score_share", "E1a largest score share"),
                    ("e1b_max_loo_shift", "E1b largest leave-one-out shift")):
        o = ex[s]
        wn_, ln_ = o["n_withheld_with_t_verdict"], o["n_let_through_with_t_verdict"]
        rows.append((name, o["false_withhold_main"], o["detection"], wn_, round(o["t_rate_withheld"] * wn_),
                     ln_, round(o["t_rate_let_through"] * ln_)))
    lines = []
    for name, fwr, det, wn_, wk_, ln_, lk_ in rows:
        n, k = wn_ + ln_, wk_ + lk_
        lines.append(f"{name} & {fwr:.3f} & {det:.3f} & {wn_ / n:.3f} & {wk_ / k:.3f} & {wk_ / wn_:.3f} & {lk_ / ln_:.3f}\\\\")
    (TAB / "tab_screens.tex").write_text("\n".join(lines) + "\n")


def main():
    cells, shape, failing, thr = load()
    TAB.mkdir(parents=True, exist_ok=True)
    fig_size_map(cells)
    mech = mechanism_by_C(cells, failing, thr)
    (TAB / "mechanism_by_C.json").write_text(json.dumps(mech, indent=1))
    fig_part2(shape, mech)
    tab_size(cells)
    tab_failing(cells, failing)
    tab_shape(shape, thr)
    tab_screens(shape, mech)
    tot = {k: sum(m[k] for m in mech.values()) for k in ("wh_n", "wh_k", "lt_n", "lt_k")}
    print("mechanism pooled:", tot, tot["wh_k"] / tot["wh_n"], tot["lt_k"] / tot["lt_n"])
    for C, m in mech.items():
        print(C, round(m["wh_k"] / m["wh_n"], 3), m["wh_n"], round(m["lt_k"] / m["lt_n"], 3), m["lt_n"])


if __name__ == "__main__":
    main()
