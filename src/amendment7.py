"""Amendment 7 (exploratory, after the Amendment 6 results): the cluster jackknife (CR3) as a repair method.

    python src/amendment7.py

For every sweep cell, from the stored cluster means and weights: CV3 = ((G-1)/G) sum_c (b_(-c) - b)^2,
centred at the full-sample weighted mean b; reject when |b| > t(G-1, 0.975) * sqrt(CV3), no abstention.
Arms as Amendment 4 T3: null, +3s, -3s with s the SD of b over the cell's null panels.
Writes results/amendment7/j1.json.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.stats import t as tdist  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import amendment4 as a4  # noqa: E402
import amendment5 as a5  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "amendment7"


def cv3_se(m, W):
    """CV3 standard error of the weighted mean, batched over replications (rows of m, W)."""
    G = m.shape[-1]
    tot = (W * m).sum(-1, keepdims=True)
    wt = W.sum(-1, keepdims=True)
    b = tot / wt
    with np.errstate(divide="ignore", invalid="ignore"):
        loo = (tot - W * m) / (wt - W)
    return np.sqrt((G - 1) / G * ((loo - b) ** 2).sum(-1))


def j1_cell(cid):
    cell = a4.cells()[cid]
    with np.load(RES / "reps" / f"cell_{cid}.npz") as f:
        m, W = f["cluster_means"], f["cluster_weights"]
    R, C = m.shape
    b0 = a4.wmean(m, W)
    s = b0.std(ddof=1)
    crit = tdist.ppf(0.975, C - 1)
    row = dict(cell_id=cid, C=C, skew_label=cell["skew_label"], rho=cell["rho"], block=cell["block"], n=R)
    for arm, d in (("null", 0.0), ("plus", 3 * s), ("minus", -3 * s)):
        se = cv3_se(m + d, W)
        rj = np.isfinite(se) & (np.abs(b0 + d) > crit * se)
        row[f"cr3_{arm}"] = float(rj.mean())
        if arm == "null":
            row["cr3_over_cr1_se"] = float(np.median(se / a4.cr1_se(m, W)))
    return row


def main():
    rows = [j1_cell(c) for c in sorted(a4.cells())]
    fc = set(a4.failing())
    F = [r for r in rows if r["cell_id"] in fc]
    tab = {f"{'weak' if w else 'avg'}_{bar}": a5.repairs(F, "cr3", bar, w) for w in (False, True) for bar in a5.BARS}
    ctrl = [r for r in rows if r["block"] == "main" and r["skew_label"] == "0" and r["C"] >= 8]
    mid = [r for r in F if r["skew_label"] != "414.36"]
    top = [r for r in F if r["skew_label"] == "414.36"]
    mean = lambda rs, k: float(np.mean([r[k] for r in rs]))  # noqa: E731
    summ = dict(gauss_min=min(r["cr3_null"] for r in ctrl), gauss_max=max(r["cr3_null"] for r in ctrl),
                null_mid=mean(mid, "cr3_null"), null_top=mean(top, "cr3_null"),
                power_plus=mean(F, "cr3_plus"), power_minus=mean(F, "cr3_minus"),
                se_ratio_median_failing=float(np.median([r["cr3_over_cr1_se"] for r in F])))
    rep = tab["avg_0.5"]
    verdict = dict(expected="fewer than half repaired at 4-11.16 and none at 414.36",
                   held=bool(rep["4-11.16"][0] < rep["4-11.16"][1] / 2 and rep["414.36"][0] == 0))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "j1.json").write_text(json.dumps(dict(repairs=tab, summary=summ, verdict=verdict, cells=rows), indent=1))
    print(json.dumps(dict(repairs={k: {g: f"{v[0]}/{v[1]}" for g, v in d.items()} for k, d in tab.items()},
                          summary={k: round(v, 3) for k, v in summ.items()}, verdict=verdict), indent=1))


if __name__ == "__main__":
    main()
