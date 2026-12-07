"""Check that our cluster score bootstrap (CSB) reimplementation reproduces Chiang, Sasaki and Wang (arXiv:2308.10138v8).

    python checks/csb_reproduction.py [--workers N]

1. Equivalence: a general-regression CSB, run on a weighted mean written as a regression on a constant, gives the
   same bootstrap statistics as src/amendment8.py's csb_stats for the same random draws.
2. Reproduction: their Section 5 design (G = 50, K = 5 covariates, normal errors, cluster sizes ceil(Pareto(1, alpha)),
   treated share ceil(0.2 G), equicorrelated (1/2) covariates and errors, controls 0.2 * F_Beta(2,2)^-1(Phi(.)),
   errors scaled 0.2 for controls; theta = 1). Coverage of the 95% interval for theta_1 by CSB (equal-tailed, their
   Algorithm 1 for b, M = 999) and by CR1 with normal critical values, at alpha = 1.5 and 2.0, 2,000 iterations each.
   Fixed before running: values read off their Figure 2 (left panel) are CSB 0.961 / 0.970 and CR1 0.860 / 0.880
   at alpha = 1.5 / 2.0, read to about +-0.003; the check passes when each of our four coverages is within
   2 Monte Carlo standard errors plus 0.003 of the read-off value.
Writes checks/csb_reproduction.json.

    python checks/csb_reproduction.py --precise [--workers N]

3. Precise rerun (added 7 Dec 2026 after the first run, because the alpha = 2 CSB gap of 0.010 was about 2.1
   combined standard errors). Fresh seeds (SeedSequence([97, ...]) for data, [98, ...] for the bootstrap),
   10,000 iterations per alpha as in their study. Their curves were re-read by pixel from the embedded
   Figure 2 image, calibrated on the five y-axis ticks (read error under 0.001): CSB 0.961 / 0.970,
   CR1 0.860 / 0.881 at alpha = 1.5 / 2.0. Fixed before running: passes when each of our four coverages is
   within 2 * sqrt(se_ours^2 + se_theirs^2) + 0.001 of the pixel value, se_theirs from their 10,000 iterations.
   Writes checks/csb_reproduction_precise.json. Whatever the outcome, both runs are reported.
   Result: FAIL (CSB 0.948 / 0.959; CR1 0.845 / 0.876). CR1 involves no bootstrap and is also low at 1.5,
   so the design reading is suspect. Post-hoc diagnostic, not a pass rule: CSB_SIZES=lomax reruns with
   cluster sizes ceil(Lomax(alpha)) (support from 0, as R's actuar::rpareto), writing *_lomax.json.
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
from scipy.stats import beta as betad  # noqa: E402
from scipy.stats import norm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import amendment8 as a8  # noqa: E402

M = 999
READ = {1.5: dict(csb=0.961, cr1=0.860), 2.0: dict(csb=0.970, cr1=0.880)}
ITERS = 2000


def csb_general_stats(A, c, h, theta_hat_r, beta, rng, G):
    """Bootstrap statistics for r'theta from per-cluster A_g = X_g'X_g (G,k,k) and c_g = X_g'Y_g (G,k)."""
    H = np.linalg.inv(A.sum(0))
    w = rng.multinomial(beta, np.full(G, 1.0 / G), size=M)
    th = (G / beta) * (w @ c) @ H.T                       # (M, k)
    a = A @ h                                             # (G, k): A_g h
    hs = (c @ h)[None, :] - th @ a.T                      # (M, G): h'S_g,j
    s2 = (G / beta) ** 2 * (w * hs ** 2).sum(1)
    d = (G / beta) * (w @ (c @ h))                        # r'theta_bj = h'sum w c (H symmetric)
    with np.errstate(divide="ignore", invalid="ignore"):
        T = (d - theta_hat_r) / np.sqrt(s2)
    return np.sort(T[np.isfinite(T)])


def equivalence():
    rng = np.random.default_rng(5)
    G = 13
    m, W = rng.lognormal(size=G), rng.uniform(1, 5, G)
    b = (W * m).sum() / W.sum()
    A = W[:, None, None] * np.ones((G, 1, 1))
    c = (W * m)[:, None]
    h = np.linalg.inv(A.sum(0)) @ np.array([1.0])
    worst = 0.0
    for beta in (4, 9, 13):
        T1 = a8.csb_stats(m, W, b, beta, np.random.default_rng(np.random.SeedSequence([1, beta])))
        T2 = csb_general_stats(A, c, h, b, beta, np.random.default_rng(np.random.SeedSequence([1, beta])), G)
        worst = max(worst, float(np.max(np.abs(T1 - T2))))
    return worst


SIZES = os.environ.get("CSB_SIZES", "pareto")  # "lomax": post-hoc diagnostic, N_g = max(1, ceil(Lomax(alpha)))


def draw(alpha, K, G, rng):
    N = np.ceil(1.0 + rng.pareto(alpha, G)).astype(int) if SIZES == "pareto" else np.maximum(1, np.ceil(rng.pareto(alpha, G))).astype(int)
    T = np.zeros(G)
    T[: math.ceil(0.2 * G)] = 1.0
    A, c = [], []
    for g in range(G):
        n = N[g]
        eq = lambda: math.sqrt(0.5) * rng.standard_normal() + math.sqrt(0.5) * rng.standard_normal(n)  # noqa: E731
        X = np.column_stack([np.ones(n), np.full(n, T[g])] + [0.2 * betad.ppf(norm.cdf(eq()), 2, 2) for _ in range(K)])
        U = eq() * (1.0 if T[g] else 0.2)
        Y = X.sum(1) + U
        A.append(X.T @ X)
        c.append(X.T @ Y)
    return np.array(A), np.array(c), int(N.sum())


PIXEL = {1.5: dict(csb=0.961, cr1=0.860), 2.0: dict(csb=0.970, cr1=0.881)}
SEEDS = [95, 96]


def one_iter(args):
    alpha, it = args[:2]
    seeds = args[2] if len(args) > 2 else SEEDS
    G, K = 50, 5
    rng = np.random.default_rng(np.random.SeedSequence([seeds[0], int(alpha * 10), it]))
    A, c, Nt = draw(alpha, K, G, rng)
    k = A.shape[1]
    H = np.linalg.inv(A.sum(0))
    th = H @ c.sum(0)
    r = np.zeros(k)
    r[1] = 1.0
    h = H @ r
    S = c - A @ th
    se = math.sqrt(G / (G - 1) * (Nt - 1) / (Nt - k) * ((S @ h) ** 2).sum())
    t = (th[1] - 1.0) / se
    cr1 = abs(t) <= norm.ppf(0.975)
    cands = a8.csb_candidates(G)
    dist = [csb_general_stats(A, c, h, th[1], bc, np.random.default_rng(np.random.SeedSequence([seeds[1], int(alpha * 10), it, j])), G)
            for j, bc in enumerate(cands)]
    dd = [a8.ks(dist[i], dist[i + 1]) for i in range(len(cands) - 1)]
    j = dd.index(min(dd))
    Tj = dist[j]
    lo = Tj[max(0, math.ceil(0.025 * Tj.size) - 1)]
    hi = Tj[max(0, math.ceil(0.975 * Tj.size) - 1)]
    return alpha, bool(lo <= t <= hi), bool(cr1)


def main(workers):
    out = dict(equivalence_max_abs_diff=equivalence())
    print("equivalence max |diff|", out["equivalence_max_abs_diff"], flush=True)
    jobs = [(a, i) for a in READ for i in range(ITERS)]
    from multiprocessing import Pool
    with Pool(workers) as p:
        res = p.map(one_iter, jobs, chunksize=20)
    for a in READ:
        rs = [r for r in res if r[0] == a]
        cov = {"csb": float(np.mean([r[1] for r in rs])), "cr1": float(np.mean([r[2] for r in rs]))}
        row = {}
        for m_, v in cov.items():
            se = math.sqrt(v * (1 - v) / len(rs))
            row[m_] = dict(ours=v, mc_se=se, read_off=READ[a][m_], within=bool(abs(v - READ[a][m_]) <= 2 * se + 0.003))
        out[f"alpha_{a}"] = row
        print(a, json.dumps(row), flush=True)
    out["pass"] = bool(all(out[f"alpha_{a}"][m_]["within"] for a in READ for m_ in ("csb", "cr1")))
    (ROOT / "checks" / "csb_reproduction.json").write_text(json.dumps(out, indent=1))
    print("PASS" if out["pass"] else "FAIL")


def precise(workers, iters=10000):
    from multiprocessing import Pool
    jobs = [(a, i, [97, 98]) for a in PIXEL for i in range(iters)]
    with Pool(workers) as p:
        res = p.map(one_iter, jobs, chunksize=50)
    out = {}
    for a in PIXEL:
        rs = [r for r in res if r[0] == a]
        row = {}
        for k, idx in (("csb", 1), ("cr1", 2)):
            v = float(np.mean([r[idx] for r in rs]))
            se_o = math.sqrt(v * (1 - v) / len(rs))
            ref = PIXEL[a][k]
            se_t = math.sqrt(ref * (1 - ref) / 10000)
            tol = 2 * math.sqrt(se_o ** 2 + se_t ** 2) + 0.001
            row[k] = dict(ours=v, mc_se=se_o, pixel=ref, their_se=se_t, z=(v - ref) / math.sqrt(se_o ** 2 + se_t ** 2),
                          within=bool(abs(v - ref) <= tol))
        out[f"alpha_{a}"] = row
        print(a, json.dumps(row), flush=True)
    out["pass"] = bool(all(out[f"alpha_{a}"][k]["within"] for a in PIXEL for k in ("csb", "cr1")))
    out["sizes"] = SIZES
    (ROOT / "checks" / ("csb_reproduction_precise.json" if SIZES == "pareto" else f"csb_reproduction_precise_{SIZES}.json")).write_text(json.dumps(out, indent=1))
    print("PASS" if out["pass"] else "FAIL")


if __name__ == "__main__":
    w = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 16
    precise(w) if "--precise" in sys.argv else main(w)
