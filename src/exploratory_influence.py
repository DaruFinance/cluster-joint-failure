"""Amendment 3 (exploratory, after the results): two influence statistics next to S1-S4.

    python src/exploratory_influence.py --workers 12

E1a largest score share  max_g s_g^2 / sum s_g^2,             s_g = W_g (m_g - b)
E1b largest leave-one-out shift  max_g |b_(-g) - b| / (sqrt(sum s_g^2) / sum W)
Calibration panels are regenerated from the B9 seeds; S1 on them must equal results/calibration.npz.
Writes results/exploratory_influence.json.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyse  # noqa: E402
import core  # noqa: E402

RES = Path(__file__).resolve().parents[1] / "results"
NAMES = ["e1a_max_score_share", "e1b_max_loo_shift"]


def influence(m, W):
    """m, W: (..., C). Returns (E1a, E1b) with the leading shape."""
    m, W = np.asarray(m, float), np.asarray(W, float)
    tot = W.sum(-1, keepdims=True)
    b = (W * m).sum(-1, keepdims=True) / tot
    s = W * (m - b)
    ss = (s ** 2).sum(-1)
    e1a = (s ** 2).max(-1) / ss
    loo = ((W * m).sum(-1, keepdims=True) - W * m) / (tot - W)
    e1b = np.abs(loo - b).max(-1) / (np.sqrt(ss) / tot[..., 0])
    return e1a, e1b


def _calib(args):
    C, ri = args
    rho = core.RHOS[ri]
    cell = dict(C=C, weight_skew=1.0, sigma=0.0, cluster_effect=core.cluster_effect_scale(0.0, rho))
    ms, Ws, s1 = [], [], []
    for r in range(core.MAIN_REPS):
        rng = np.random.default_rng(np.random.SeedSequence([core.CALIB_SEED, C, ri, r]))
        v, w, _, _ = core.draw_panel(rng, cell)
        m, W = core.cluster_summaries(v, w, C)
        ms.append(m); Ws.append(W); s1.append(core.shape_stats(m, W)[1])
    e1a, e1b = influence(np.array(ms), np.array(Ws))
    return C, ri, e1a, e1b, np.array(s1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    cal_stored = np.load(RES / "calibration.npz")
    jobs = [(C, ri) for C in core.CS for ri in range(len(core.RHOS))]
    cal = {}
    with Pool(a.workers) as pool:
        for C, ri, e1a, e1b, s1 in pool.imap_unordered(_calib, jobs):
            stored = cal_stored[f"C{C}_rho{ri}"][:, 1]  # columns: skew_signed, S1, ...
            if not np.array_equal(stored, s1):
                raise SystemExit(f"regenerated calibration panels differ from the stored ones at C={C} rho_index={ri}")
            cal[(C, ri)] = (e1a, e1b)
    thr = {}
    for C in core.CS:
        thr[C] = {}
        for j, s in enumerate(NAMES):
            allv = np.concatenate([cal[(C, ri)][j] for ri in range(len(core.RHOS))])
            t = analyse.threshold(allv)
            thr[C][s] = dict(threshold=t, calibration_withhold=float((allv > t).mean()),
                             per_rho_withhold=[float((cal[(C, ri)][j] > t).mean()) for ri in range(len(core.RHOS))])

    cells = json.loads((RES / "cells.json").read_text())["cells"]
    failing = set(json.loads((RES / "failing_cells.json").read_text())["primary_0.10"])

    def stats(c):
        with np.load(RES / "reps" / f"cell_{c['cell_id']}.npz") as f:
            e = influence(f["cluster_means"], f["cluster_weights"])
            return e, f["t_avail"].copy(), f["t_reject"].copy()

    out = dict(note="Amendment 3: exploratory, defined and calibrated after the results", thresholds=thr)
    ctrl = [c for c in cells if c["block"] == "main" and c["skew_label"] == "0"]
    fcells = [c for c in cells if c["cell_id"] in failing]
    cache = {c["cell_id"]: stats(c) for c in ctrl + fcells}
    for j, s in enumerate(NAMES):
        k = n = 0
        for c in ctrl:
            e, _, _ = cache[c["cell_id"]]
            k += int((e[j] > thr[c["C"]][s]["threshold"]).sum()); n += e[j].size
        ps, ns, wk, wn, lk, ln = [], [], 0, 0, 0, 0
        byC = {}
        for c in fcells:
            e, av, rj = cache[c["cell_id"]]
            wh = e[j] > thr[c["C"]][s]["threshold"]
            ps.append(float(wh.mean())); ns.append(wh.size)
            byC.setdefault(c["C"], []).append((float(wh.mean()), wh.size))
            wk += int((wh & av & rj).sum()); wn += int((wh & av).sum())
            lk += int((~wh & av & rj).sum()); ln += int((~wh & av).sum())
        m, se, kk = analyse.pooled(ps, ns)
        out[s] = dict(false_withhold_main=k / n, false_withhold_se=math.sqrt((k / n) * (1 - k / n) / n), n_control=n,
                      detection=m, detection_se=se, n_failing_cells=kk,
                      detection_by_C={C: analyse.pooled([p for p, _ in v], [q for _, q in v])[0]
                                      for C, v in sorted(byC.items())},
                      t_rate_withheld=wk / wn if wn else None, n_withheld_with_t_verdict=wn,
                      t_rate_let_through=lk / ln if ln else None, n_let_through_with_t_verdict=ln)
    (RES / "exploratory_influence.json").write_text(json.dumps(out, indent=1))
    for s in NAMES:
        o = out[s]
        print(s, "fw", round(o["false_withhold_main"], 4), "det", round(o["detection"], 3), "se", round(o["detection_se"], 4),
              "t withheld", round(o["t_rate_withheld"], 3), o["n_withheld_with_t_verdict"],
              "through", round(o["t_rate_let_through"], 3), o["n_let_through_with_t_verdict"])
        print("  by C", {C: round(v, 3) for C, v in o["detection_by_C"].items()})


if __name__ == "__main__":
    main()
