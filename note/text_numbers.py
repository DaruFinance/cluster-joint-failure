"""Analytic and pooled numbers quoted in the note's text that are not in a results table.

    python note/text_numbers.py

Every printed number is either closed-form (lognormal tail facts, the sample-skewness bound)
or a pooled count from results/ files.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import core  # noqa: E402

RES = ROOT / "results"


def main():
    print("1. Lognormal X = exp(sigma Z). Half of E[X] comes from Z > sigma; half of E[X^2] from Z > 2 sigma.")
    for lab, gamma, sigma in core.SKEWS[1:]:
        p1, p2 = norm.sf(sigma), norm.sf(2 * sigma)
        print(f"  skew {lab:>6}: sigma {sigma:.4f}  P(Z>sigma) {p1:.4f}  P(Z>2sigma) {p2:.2e}  "
              + "  ".join(f"C={C}: none above sigma {(1 - p1) ** C:.3f}, none above 2sigma {(1 - p2) ** C:.4f}"
                          for C in (8, 20, 50)))
    print("2. Largest attainable |S1| with sd at ddof=1: (C-2)(C-1)/C^1.5, versus the C threshold")
    thr = json.loads((RES / "thresholds.json").read_text())["thresholds"]
    for C in core.CS:
        print(f"  C={C}: max {(C - 2) * (C - 1) / C ** 1.5:.3f}  threshold {thr[str(C)]['s1_abs_skew']['threshold']:.3f}")
    print("3. Failing cells, t verdict panels, S1 screen (pooled)")
    mech = json.loads((ROOT / "note" / "tables" / "mechanism_by_C.json").read_text())
    wh_n = sum(m["wh_n"] for m in mech.values()); wh_k = sum(m["wh_k"] for m in mech.values())
    lt_n = sum(m["lt_n"] for m in mech.values()); lt_k = sum(m["lt_k"] for m in mech.values())
    n, k = wh_n + lt_n, wh_k + lt_k
    print(f"  panels with a t verdict {n}, withheld {wh_n} ({wh_n / n:.3f}); false rejections {k}, "
          f"on withheld panels {wh_k} ({wh_k / k:.3f}); t rate before screen {k / n:.3f}, after {lt_k / lt_n:.3f}")
    ex = json.loads((RES / "exploratory_influence.json").read_text())
    for s in ("e1a_max_score_share", "e1b_max_loo_shift"):
        o = ex[s]
        nn = o["n_withheld_with_t_verdict"] + o["n_let_through_with_t_verdict"]
        kw = round(o["t_rate_withheld"] * o["n_withheld_with_t_verdict"])
        kl = round(o["t_rate_let_through"] * o["n_let_through_with_t_verdict"])
        print(f"  {s}: withheld share of t-verdict panels {o['n_withheld_with_t_verdict'] / nn:.3f}; "
              f"share of false rejections on withheld panels {kw / (kw + kl):.3f} ({kw} of {kw + kl})")
    print("4. Total replications")
    cells = json.loads((RES / "cells.json").read_text())["cells"]
    print("  ", sum(c["reps_run"] for c in cells), "over", len(cells), "cells")
    sc = [c for c in cells if c["block"] == "main" and c["skew_label"] == "0" and c["C"] >= 8]
    for e in ("t", "wild", "two_way", "percentile"):
        dev = max(abs(c[f"{e}_rate"] - 0.05) / math.sqrt(0.05 * 0.95 / c[f"{e}_n_verdict"]) for c in sc)
        lo = min(c[f"{e}_rate"] for c in sc); hi = max(c[f"{e}_rate"] for c in sc)
        print(f"  Gaussian control C>=8, {e}: range {lo:.3f}-{hi:.3f}, max |rate-0.05| in null SEs {dev:.2f}")


if __name__ == "__main__":
    main()
