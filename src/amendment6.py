"""Amendment 6 (exploratory, after the Amendment 5 results): the returns-panel subset test.

    python src/amendment6.py

Panel: daily simple returns of 50 Binance spot coins (data/top50_logret.parquet, hash-checked),
cluster = coin, one row per coin-day. Runs the Amendment 5 X3 methods on 2,000 coin subsets per C,
without replacement (seed 80) and with replacement (seed 81), testing the full-panel mean.
Also writes the descriptive fill-count decomposition (with-replacement rates, top-market share).
Writes results/amendment6/r1.json.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import t as tdist  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import amendment4 as a4  # noqa: E402
import amendment5 as a5  # noqa: E402
import core  # noqa: E402
import precision  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "amendment6"


def load_returns():
    p = ROOT / "data" / "top50_logret.parquet"
    want = (ROOT / "data" / "top50_logret.sha256").read_text().split()[0]
    assert hashlib.sha256(p.read_bytes()).hexdigest() == want, "returns file hash mismatch"
    d = np.expm1(pd.read_parquet(p))
    keys = list(d.columns)
    rows = [d[k].dropna().to_numpy() for k in keys]
    m = np.array([r.mean() for r in rows])
    W = np.array([float(len(r)) for r in rows])
    within = np.array([r.var(ddof=1) for r in rows])
    return keys, m, W, within


def panel_stats(m, W, within):
    samp = within / W
    eff = m.var(ddof=1) - samp.mean()
    return dict(clusters=len(m), rows=int(W.sum()), full_mean=float((m * W).sum() / W.sum()),
                rho=float(math.sqrt(max(eff, 0)) / math.sqrt(samp.mean())),
                realised_skewness=float(core.shape_stats(m, np.ones(len(m)))[0]))


def subset_test(M, WW, mu0, C, seed, replace, thr):
    names = ["percentile", "note_t", "sign_flip", "cr2_bm", "pct_t", "johnson_w"]
    rej = {k: np.zeros(2000, bool) for k in names}
    avail, wh = np.zeros(2000, bool), np.zeros(2000, bool)
    crit = tdist.ppf(0.975, C - 1)
    for i in range(2000):
        rng = np.random.default_rng(np.random.SeedSequence([seed, C, i]))
        pick = rng.choice(len(M), C, replace=replace)
        m, W = M[pick], WW[pick]
        b = (W * m).sum() / W.sum()
        se = a4.cr1_se(m[None], W[None])[0]
        ke = core.effective_clusters(W)
        av = se > 0 and ke >= core.MIN_CLUSTERS
        avail[i] = av
        df = max(1, int(math.floor(ke))) - 1
        rej["note_t"][i] = av and abs(b - mu0) > core.t_crit_95(df) * se
        idx = rng.integers(0, C, (400, C))
        draws = (W[idx] * m[idx]).sum(1) / W[idx].sum(1)
        lo, hi = np.percentile(draws, [2.5, 97.5])
        rej["percentile"][i] = av and hi > lo and (lo > mu0 or hi < mu0)
        hits, n = precision.wild_exact_hits(W * (m - mu0) / W.sum())
        rej["sign_flip"][i] = hits / n < 0.05
        bb, se2, df2 = a4.cr2_bm((m - mu0)[None], W[None])
        rej["cr2_bm"][i] = se2[0] > 0 and abs(bb[0]) > tdist.ppf(0.975, df2[0]) * se2[0]
        idx = rng.integers(0, C, (999, C))
        Wb, mb = W[idx], m[idx]
        bs = (Wb * mb).sum(1) / Wb.sum(1)
        ses = np.sqrt(((Wb * (mb - bs[:, None])) ** 2).sum(1) * C / (C - 1)) / Wb.sum(1)
        ok = ses > 0
        if se > 0 and ok.sum() > 10:
            q1, q2 = np.quantile((bs[ok] - b) / ses[ok], [0.025, 0.975])
            tt = (b - mu0) / se
            rej["pct_t"][i] = tt < q1 or tt > q2
        if se > 0:
            rej["johnson_w"][i] = abs(a5.johnson_weighted(m[None], W[None], mu0)[0]) > crit
        wh[i] = core.shape_stats(m, W)[1] > thr[str(C)]["s1_abs_skew"]["threshold"]
    r = {k: float(v[avail].mean()) if k in ("note_t", "percentile") else float(v.mean()) for k, v in rej.items()}
    r.update(note_t_verdict_rate=float(avail.mean()),
             s1_withhold_rate=float(wh.mean()),
             t_rate_withheld=float(rej["note_t"][avail & wh].mean()) if (avail & wh).any() else None,
             t_rate_let_through=float(rej["note_t"][avail & ~wh].mean()) if (avail & ~wh).any() else None)
    return r


def main():
    thr = json.loads((RES / "thresholds.json").read_text())["thresholds"]
    keys, M, W, within = load_returns()
    st = panel_stats(M, W, within)
    out = dict(returns=dict(panel=st))
    print("returns panel", json.dumps(st))
    for C in (8, 13, 20):
        for seed, rep in ((80, False), (81, True)):
            r = subset_test(M, W, st["full_mean"], C, seed, rep, thr)
            out["returns"][f"C{C}_{'with' if rep else 'without'}"] = r
            print("returns", C, "with" if rep else "without", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    # descriptive: fill-count panel with replacement, and top-market share
    fk, FM, FW = a5.load_real()
    mu = float((FM * FW).sum() / FW.sum())
    o = np.argsort(-FM)
    k = int(np.searchsorted(np.cumsum(FM[o]) / FM.sum(), 0.5)) + 1
    fills = dict(markets_carrying_half=k, top_markets=[fk[i] for i in o[:k]],
                 top_shares=[float(x) for x in FM[o[:k]] / FM.sum()])
    for C in (8, 13, 20):
        fills[f"C{C}_with"] = subset_test(FM, FW, mu, C, 71, True, thr)
        print("fills with replacement", C, round(fills[f"C{C}_with"]["note_t"], 3))
    out["fills_descriptive"] = fills
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "r1.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
