"""Amendment 8 (exploratory, after the Amendment 7 results): three recent procedures.

    python src/amendment8.py run [--workers N]   # K1, K2, K3 on the failing and Gaussian-control cells
    python src/amendment8.py report   # pool per-cell files into results/amendment8/k.json

K1  Gafarov and Ura (2026) analytic critical value on the CR0 t statistic.
K2  Chiang, Sasaki and Wang (2025) cluster score bootstrap, resample size by their Algorithm 1 (first 600 reps).
K3  MacKinnon, Nielsen and Webb (2023) WCR-V and WCU-B wild bootstraps with CV3, Webb weights.
Arms as Amendment 4 T3: null, +3s, -3s with s the SD of the weighted mean over the cell's null panels; H0: mean 0.
Per-cell rows go to results/amendment8/cells/cell_<id>.json so an interrupted run resumes.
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
from scipy.stats import norm  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import amendment4 as a4  # noqa: E402
import amendment5 as a5  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "amendment8"
ARMS = (("null", 0), ("plus", 1), ("minus", 2))
METHODS = ("gu", "csb", "wcr_v", "wcu_b")
B = 999
M = 999
K2_REPS = 600
Z = norm.ppf(0.975)


# ---------------------------------- K1 ----------------------------------

def gu_reject(m, W):
    """Gafarov-Ura analytic critical value for the weighted mean = WLS on a constant; H0: mean 0. Batched over rows."""
    G = m.shape[-1]
    tot = W.sum(-1, keepdims=True)
    b = (W * m).sum(-1, keepdims=True) / tot
    Pi = G / tot
    e = Pi * W * (m - b)
    sig = np.sqrt((e ** 2).mean(-1, keepdims=True))
    t = np.sqrt(G) * b[..., 0] / sig[..., 0]
    w1 = e / sig
    pw = Pi * W
    g11 = -(pw ** 2).mean(-1)
    mu12a = (w1 * w1).mean(-1)
    mu12b = (w1 * pw * w1).mean(-1)
    mu22 = (w1 ** 2 * (g11[..., None] + 2 * pw)).mean(-1)
    mu111 = (w1 ** 3).mean(-1)
    mu1111 = (w1 ** 4).mean(-1)
    quad = g11 * mu12a ** 2 + 2 * mu12a * mu12b
    n1 = -mu111 / 2
    n2 = 2 * mu111 ** 2 + mu22 + 2 * quad
    n3 = -3.5 * mu111
    n4 = -2 * mu1111 + 28 * mu111 ** 2 + 6 * mu22 + 24 * quad
    k1, k2, k3, k4 = n1, n2 - n1 ** 2, n3 - 3 * n1, n4 - 4 * n1 * n3 - 6 * n2 + 12 * n1 ** 2
    he1, he3, he5 = Z, Z ** 3 - 3 * Z, Z ** 5 - 10 * Z ** 3 + 15 * Z
    q2 = -(0.5 * (k2 + k1 ** 2) * he1 + (k4 + 4 * k1 * k3) / 24 * he3 + k3 ** 2 / 72 * he5)
    cv = Z - q2 / G
    return np.abs(t) > cv, cv


# ---------------------------------- K2 ----------------------------------

def csb_candidates(G):
    out, l = [], 1
    while True:
        bl = math.ceil(0.99 ** l * G ** 0.99)
        if bl < 2:
            break
        if not out or bl != out[-1]:
            out.append(bl)
        l += 1
    return out


def csb_stats(m, W, b, beta, rng):
    G = m.size
    tot = W.sum()
    w = rng.multinomial(beta, np.full(G, 1.0 / G), size=M)
    d = (G / beta) * (w * (W * m)).sum(1) / tot
    s2 = (G / beta) ** 2 * (w * (W * (m[None] - d[:, None])) ** 2).sum(1) / tot ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        T = (d - b) / np.sqrt(s2)
    return np.sort(T[np.isfinite(T)])


def ks(a, c):
    grid = np.concatenate([a, c])
    return np.max(np.abs(np.searchsorted(a, grid, "right") / a.size - np.searchsorted(c, grid, "right") / c.size))


def csb_reject(m, W, cid, r, arm):
    G = m.size
    tot = W.sum()
    b = (W * m).sum() / tot
    se = math.sqrt(G / (G - 1) * ((W * (m - b)) ** 2).sum()) / tot
    if se <= 0:
        return False, 0
    t = b / se
    cands = csb_candidates(G)
    dist = [csb_stats(m, W, b, bc, np.random.default_rng(np.random.SeedSequence([90, cid, r, arm, k])))
            for k, bc in enumerate(cands)]
    if len(cands) == 1:
        k = 0
    else:
        dd = [ks(dist[i], dist[i + 1]) if dist[i].size and dist[i + 1].size else np.inf for i in range(len(cands) - 1)]
        best = min(dd)
        k = min(i for i, v in enumerate(dd) if v == best)  # candidates fall with l, so the first is the largest b
    T = dist[k]
    if T.size == 0:
        return False, cands[k]
    lo = T[max(0, math.ceil(0.025 * T.size) - 1)]
    hi = T[max(0, math.ceil(0.975 * T.size) - 1)]
    return bool(t < lo or t > hi), cands[k]


# ---------------------------------- K3 ----------------------------------

def a7_cv3_sq(m, W):
    G = m.shape[-1]
    tot = (W * m).sum(-1, keepdims=True)
    wt = W.sum(-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        loo = (tot - W * m) / (wt - W)
    return (G - 1) / G * ((loo - tot / wt) ** 2).sum(-1)


def wild_cv3_reject(s, W, t, v):
    """Wild bootstrap with scores s (G,), weights v (B, G); bootstrap t uses CV3; symmetric p-value."""
    G = W.size
    wt = W.sum()
    vs = v * s
    S = vs.sum(1)
    d = S / wt
    loo = (S[:, None] - vs) / (wt - W)
    se = np.sqrt((G - 1) / G * ((loo - d[:, None]) ** 2).sum(1))
    with np.errstate(divide="ignore", invalid="ignore"):
        ts = d / se
    ok = np.isfinite(ts)
    return np.mean(np.abs(ts[ok]) >= abs(t) * (1.0 - 1e-9)) < 0.05


def k3_reject(m, W, cid, r, arm):
    G = m.size
    wt = W.sum()
    b = (W * m).sum() / wt
    se = math.sqrt(a7_cv3_sq(m[None], W[None])[0])
    if not se > 0:
        return False, False
    t = b / se
    v = np.random.default_rng(np.random.SeedSequence([91, cid, r, arm])).choice(a4.WEBB, size=(B, G))
    loo_b = (wt * b - W * m) / (wt - W)
    wcr = wild_cv3_reject(W * m, W, t, v)
    wcu = wild_cv3_reject(wt * (b - loo_b), W, t, v)
    return wcr, wcu


# ---------------------------------- cells ----------------------------------

def scope():
    cs = a4.cells()
    fc = set(a4.failing())
    ctrl = [c for c in cs if cs[c]["block"] == "main" and cs[c]["skew_label"] == "0" and cs[c]["C"] >= 8]
    return sorted(fc) + sorted(ctrl)


def k_cell(cid):
    f = OUT / "cells" / f"cell_{cid}.json"
    if f.exists():
        return json.loads(f.read_text())
    cell = a4.cells()[cid]
    with np.load(RES / "reps" / f"cell_{cid}.npz") as z:
        m, W = z["cluster_means"], z["cluster_weights"]
    R, C = m.shape
    b0 = a4.wmean(m, W)
    s = b0.std(ddof=1)
    row = dict(cell_id=cid, C=C, skew_label=cell["skew_label"], rho=cell["rho"], block=cell["block"], n=R, n_csb=min(R, K2_REPS))
    for arm, ai in ARMS:
        d = {"null": 0.0, "plus": 3 * s, "minus": -3 * s}[arm]
        md = m + d
        rj, cv = gu_reject(md, W)
        row[f"gu_{arm}"] = float(rj.mean())
        if arm == "null":
            row["gu_cv_median"] = float(np.median(cv))
        csb = np.zeros(min(R, K2_REPS), bool)
        bs = []
        for r in range(csb.size):
            csb[r], bb = csb_reject(md[r], W[r], cid, r, ai)
            bs.append(bb)
        row[f"csb_{arm}"] = float(csb.mean())
        if arm == "null":
            row["csb_b_median"] = float(np.median(bs))
        wcr = np.zeros(R, bool)
        wcu = np.zeros(R, bool)
        for r in range(R):
            wcr[r], wcu[r] = k3_reject(md[r], W[r], cid, r, ai)
        row[f"wcr_v_{arm}"] = float(wcr.mean())
        row[f"wcu_b_{arm}"] = float(wcu.mean())
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(row))
    return row


def report():
    sc = scope()
    rows = [json.loads((OUT / "cells" / f"cell_{c}.json").read_text()) for c in sc]
    fc = set(a4.failing())
    F = [r for r in rows if r["cell_id"] in fc]
    ctrl = [r for r in rows if r["cell_id"] not in fc]
    mid = [r for r in F if r["skew_label"] != "414.36"]
    top = [r for r in F if r["skew_label"] == "414.36"]
    mean = lambda rs, k: float(np.mean([r[k] for r in rs]))  # noqa: E731
    out = dict(repairs={}, summary={}, verdict={})
    for k in METHODS:
        out["repairs"][k] = {f"{'weak' if w else 'avg'}_{bar}": a5.repairs(F, k, bar, w) for w in (False, True) for bar in a5.BARS}
        out["summary"][k] = dict(gauss_min=min(r[f"{k}_null"] for r in ctrl), gauss_max=max(r[f"{k}_null"] for r in ctrl),
                                 null_mid=mean(mid, f"{k}_null"), null_top=mean(top, f"{k}_null"),
                                 power_plus=mean(F, f"{k}_plus"), power_minus=mean(F, f"{k}_minus"))
    rep = {k: out["repairs"][k]["avg_0.5"] for k in METHODS}
    out["verdict"] = dict(expected="no method repairs a majority at 4-11.16 and none repairs more than 4 of 24 at 414.36",
                          held=bool(all(v["4-11.16"][0] <= v["4-11.16"][1] / 2 and v["414.36"][0] <= 4 for v in rep.values())))
    out["cells"] = rows
    (OUT / "k.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(dict(repairs={k: {b: f"{v['4-11.16'][0]}/{v['4-11.16'][1]} {v['414.36'][0]}/{v['414.36'][1]}" for b, v in d.items()}
                                   for k, d in out["repairs"].items()},
                          summary={k: {a: round(x, 3) for a, x in d.items()} for k, d in out["summary"].items()},
                          verdict=out["verdict"]), indent=1))


def run(workers=1):
    cs = a4.cells()
    sc = sorted(scope(), key=lambda c: -min(cs[c]["reps"], K2_REPS) * cs[c]["C"] ** 2)
    if workers == 1:
        done = map(k_cell, sc)
    else:
        from multiprocessing import Pool
        pool = Pool(workers)
        done = pool.imap_unordered(k_cell, sc)
    for i, row in enumerate(done):
        print(f"[{i + 1}/{len(sc)}] cell {row['cell_id']}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[2] == "--workers" else 1)
    else:
        report()
