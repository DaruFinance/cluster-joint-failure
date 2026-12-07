"""Amendment 9 (exploratory, after the Amendment 8 results): the cluster score bootstrap on the real-panel subsets.

    python src/amendment9.py [--workers N]

S1  On the X3 fill-count subsets (Amendment 5, SeedSequence([70, C, draw])) and the R1 return subsets
    (Amendment 6, SeedSequence([80, C, draw])), C in {8, 13, 20}, 2,000 subsets each, without replacement:
    the Amendment 8 K2 cluster score bootstrap testing the full-panel mean mu0, equal-tailed 5 percent.
    Bootstrap seeds SeedSequence([92, panel, C, draw, candidate]), panel 0 = fills, 1 = returns.
Writes results/amendment9/s1.json.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import amendment5 as a5  # noqa: E402
import amendment6 as a6  # noqa: E402
import amendment8 as a8  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "amendment9"
DRAWS = 2000
CS = (8, 13, 20)
PANELS = {0: ("fills", 70), 1: ("returns", 80)}
_DATA = {}


def data(panel):
    if panel not in _DATA:
        if panel == 0:
            _, M, WW = a5.load_real()
        else:
            _, M, WW, _ = a6.load_returns()
        _DATA[panel] = (M, WW, float((M * WW).sum() / WW.sum()))
    return _DATA[panel]


def csb_test(m, W, mu0, panel, C, i):
    G = m.size
    tot = W.sum()
    b = (W * m).sum() / tot
    se = math.sqrt(G / (G - 1) * ((W * (m - b)) ** 2).sum()) / tot
    if not se > 0:
        return False, 0
    t = (b - mu0) / se
    cands = a8.csb_candidates(G)
    dist = [a8.csb_stats(m, W, b, bc, np.random.default_rng(np.random.SeedSequence([92, panel, C, i, k])))
            for k, bc in enumerate(cands)]
    if len(cands) == 1:
        k = 0
    else:
        dd = [a8.ks(dist[j], dist[j + 1]) if dist[j].size and dist[j + 1].size else np.inf for j in range(len(cands) - 1)]
        k = dd.index(min(dd))  # first minimum = largest b (candidates fall with l)
    T = dist[k]
    if T.size == 0:
        return False, cands[k]
    lo = T[max(0, math.ceil(0.025 * T.size) - 1)]
    hi = T[max(0, math.ceil(0.975 * T.size) - 1)]
    return bool(t < lo or t > hi), cands[k]


def job(args):
    panel, C, i = args
    M, WW, mu0 = data(panel)
    rng = np.random.default_rng(np.random.SeedSequence([PANELS[panel][1], C, i]))
    pick = rng.choice(M.size, C, replace=False)
    rj, bb = csb_test(M[pick], WW[pick], mu0, panel, C, i)
    return panel, C, rj, bb


def main(workers):
    jobs = [(p, C, i) for p in PANELS for C in CS for i in range(DRAWS)]
    from multiprocessing import Pool
    with Pool(workers) as pool:
        res = pool.map(job, jobs, chunksize=50)
    out = {}
    for p, (name, _) in PANELS.items():
        out[name] = {}
        for C in CS:
            rs = [r for r in res if r[0] == p and r[1] == C]
            out[name][str(C)] = dict(reject=float(np.mean([r[2] for r in rs])), n=len(rs),
                                     b_median=float(np.median([r[3] for r in rs])))
    out["verdict"] = dict(expected="fills: at most 0.10 at every C; returns: at most 0.05 at every C",
                          fills=bool(all(v["reject"] <= 0.10 for v in out["fills"].values())),
                          returns=bool(all(v["reject"] <= 0.05 for v in out["returns"].values())))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "s1.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[1] == "--workers" else 16)
