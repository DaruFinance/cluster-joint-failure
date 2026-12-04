"""Amendment 5 (exploratory, after the Amendment 4 results): X1, X2, X3.

    python src/amendment5.py x1 --workers 24
    python src/amendment5.py x2
    python src/amendment5.py x3

X1 adds Johnson's t on the weighted mean (with and without abstention) and repair counts under
stricter power bars. X2 splits the few-treated slope cells by tail draws in each group. X3 runs the
methods on random subsets of a real panel of daily fill counts and tests the full-panel mean.
Writes results/amendment5/.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.stats import t as tdist  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import amendment4 as a4  # noqa: E402
import core  # noqa: E402
import precision  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "amendment5"
BARS = [0.50, 0.60, 0.70]


def johnson_weighted(m, W, mu0=0.0):
    """t + (g/6)(1 + 2 t^2) on the weighted mean, CR1 SE (factor G/(G-1)), g = sum s^3 / (sum s^2)^1.5."""
    b = a4.wmean(m, W)
    se = a4.cr1_se(m, W)
    s = W * (m - b[..., None])
    g = (s ** 3).sum(-1) / (s ** 2).sum(-1) ** 1.5
    t = (b - mu0) / se
    return t + g / 6 * (1 + 2 * t ** 2)


# ---------------------------------- X1 ----------------------------------

def x1_cell(cid):
    cell = a4.cells()[cid]
    with np.load(RES / "reps" / f"cell_{cid}.npz") as f:
        m, W = f["cluster_means"], f["cluster_weights"]
    R, C = m.shape
    b0 = a4.wmean(m, W)
    s = b0.std(ddof=1)
    crit = tdist.ppf(0.975, C - 1)
    ke = a4.kish(W)
    gate = ke >= core.MIN_CLUSTERS
    row = dict(cell_id=cid, C=C, skew_label=cell["skew_label"], rho=cell["rho"], block=cell["block"],
               gated_n_verdict=int(gate.sum()))
    for arm, d in (("null", 0.0), ("plus", 3 * s), ("minus", -3 * s)):
        rj = np.abs(johnson_weighted(m + d, W)) > crit
        row[f"johnson_w_{arm}"] = float(rj.mean())
        row[f"johnson_w_gated_{arm}"] = float(rj[gate].mean()) if gate.any() else None
    return row


def repairs(rows, key, bar, weak):
    out = {}
    for r in rows:
        nl, p, q = r[f"{key}_null"], r[f"{key}_plus"], r[f"{key}_minus"]
        if nl is None or p is None:
            ok = False
        else:
            pw = min(p, q) if weak else (p + q) / 2
            ok = nl <= 0.10 and pw >= bar
        g = "414.36" if r["skew_label"] == "414.36" else "4-11.16"
        out.setdefault(g, [0, 0])
        out[g][0] += int(ok)
        out[g][1] += 1
    return out


def run_x1(workers):
    fc = a4.failing()
    with Pool(workers) as p:
        new = {r["cell_id"]: r for r in p.map(x1_cell, sorted(a4.cells()))}
    t3 = {r["cell_id"]: r for r in json.loads((RES / "amendment4" / "t3.json").read_text())["cells"]}
    for cid, r in t3.items():
        r.update(new[cid])
    F = [t3[c] for c in fc]
    keys = a4.T3_METHODS + ["johnson_w", "johnson_w_gated"]
    tab = {k: {f"{'weak' if w else 'avg'}_{bar}": repairs(F, k, bar, w) for w in (False, True) for bar in BARS} for k in keys}
    ctrl = [t3[c] for c in t3 if t3[c]["block"] == "main" and t3[c]["skew_label"] == "0" and t3[c]["C"] >= 8]
    summ = {}
    for k in keys:
        g = [r[f"{k}_null"] for r in ctrl if r[f"{k}_null"] is not None]
        mid = [r for r in F if r["skew_label"] != "414.36"]
        top = [r for r in F if r["skew_label"] == "414.36"]
        mean = lambda rs, a: float(np.mean([r[f"{k}_{a}"] for r in rs if r[f"{k}_{a}"] is not None]))  # noqa: E731
        summ[k] = dict(gauss_min=min(g), gauss_max=max(g), null_mid=mean(mid, "null"), null_top=mean(top, "null"),
                       power_plus=mean(F, "plus"), power_minus=mean(F, "minus"))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "x1.json").write_text(json.dumps(dict(repairs=tab, summary=summ, cells=[new[c] for c in sorted(new)]), indent=1))
    for k in keys:
        print(k, {b: {g: f"{v[0]}/{v[1]}" for g, v in d.items()} for b, d in tab[k].items()})
        print("   ", {a: round(v, 3) for a, v in summ[k].items()})


# ---------------------------------- X2 ----------------------------------

def run_x2():
    g = a4.t5_grid()
    rows = []
    for cell in g:
        if cell["pi"] != 0.2 or cell["skew_label"] == "0":
            continue
        C, sig, nT = cell["C"], cell["sigma"], cell["n_treated"]
        D = (np.arange(C) < nT).astype(float)
        ms, Ws, tT, tC = np.zeros((600, C)), np.zeros((600, C)), np.zeros(600, bool), np.zeros(600, bool)
        for r in range(600):
            rng = np.random.default_rng(np.random.SeedSequence([50, cell["cell_index"], r]))
            v, w, _, _ = core.draw_panel(rng, cell)
            ms[r], Ws[r] = core.cluster_summaries(v, w, C)
            rng = np.random.default_rng(np.random.SeedSequence([50, cell["cell_index"], r]))
            rng.standard_normal(core.N_DATES)
            U = np.log(rng.lognormal(0.0, sig, C)) / sig
            tT[r], tC[r] = (U[:nT] > sig).any(), (U[nT:] > sig).any()
        beta, se1, _, _ = a4.slope_stats(ms, Ws, D)
        rej = np.abs(beta) > tdist.ppf(0.975, C - 1) * se1
        out = dict(C=C, skew_label=cell["skew_label"], rho=cell["rho"], n_treated=nT, cr1=float(rej.mean()))
        for name, mask in (("T_tail_C_tail", tT & tC), ("T_none_C_tail", ~tT & tC),
                           ("T_tail_C_none", tT & ~tC), ("T_none_C_none", ~tT & ~tC)):
            n = int(mask.sum())
            out[name] = dict(share=n / 600, cr1=float(rej[mask].mean()) if n else None,
                             neg_share=float((rej & mask & (beta < 0)).sum() / max(1, (rej & mask).sum())),
                             mean_se=float(se1[mask].mean()) if n else None,
                             mean_abs_beta=float(np.abs(beta[mask]).mean()) if n else None)
        rows.append(out)
        print(C, cell["skew_label"], cell["rho"], "cr1", round(out["cr1"], 3),
              {k: (round(v["share"], 3), None if v["cr1"] is None else round(v["cr1"], 3), round(v["neg_share"], 2))
               for k, v in out.items() if isinstance(v, dict)})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "x2.json").write_text(json.dumps(rows, indent=1))


# ---------------------------------- X3 ----------------------------------

def load_real():
    path = core.REPO / "reproduce" / "panels" / "sign_rule_coindays.csv"
    d = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["rule"] != "true":
                continue
            x = float(r["n_fills"])
            if math.isfinite(x):
                d.setdefault(f"{r['venue']}:{r['coin']}", []).append(x)
    keys = sorted(d)
    m = np.array([np.mean(d[k]) for k in keys])
    W = np.array([float(len(d[k])) for k in keys])
    return keys, m, W


def run_x3():
    keys, M, WW = load_real()
    G = len(keys)
    mu0 = float((M * WW).sum() / WW.sum())
    thr = json.loads((RES / "thresholds.json").read_text())["thresholds"]
    out = dict(markets=G, market_days=int(WW.sum()), full_mean=mu0,
               full_sample_skewness=core.shape_stats(M, WW)[0], sd_log_means=float(np.std(np.log(M), ddof=1)))
    print("markets", G, "days", int(WW.sum()), "mean", round(mu0, 1), "skew", round(out["full_sample_skewness"], 2),
          "sdlog", round(out["sd_log_means"], 2))
    for C in (8, 13, 20):
        names = ["percentile", "note_t", "sign_flip", "cr2_bm", "pct_t", "johnson", "johnson_w"]
        rej = {k: np.zeros(2000, bool) for k in names}
        avail = np.zeros(2000, bool)
        wh = np.zeros(2000, bool)
        neg = np.zeros(2000, bool)
        crit = tdist.ppf(0.975, C - 1)
        for i in range(2000):
            rng = np.random.default_rng(np.random.SeedSequence([70, C, i]))
            pick = rng.choice(G, C, replace=False)
            m, W = M[pick], WW[pick]
            b = (W * m).sum() / W.sum()
            neg[i] = b < mu0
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
            rej["cr2_bm"][i] = abs(bb[0]) > tdist.ppf(0.975, df2[0]) * se2[0]
            idx = rng.integers(0, C, (999, C))
            Wb, mb = W[idx], m[idx]
            bs = (Wb * mb).sum(1) / Wb.sum(1)
            ses = np.sqrt(((Wb * (mb - bs[:, None])) ** 2).sum(1) * C / (C - 1)) / Wb.sum(1)
            ok = ses > 0
            ts = (bs[ok] - b) / ses[ok]
            q1, q2 = np.quantile(ts, [0.025, 0.975])
            tt = (b - mu0) / se
            rej["pct_t"][i] = tt < q1 or tt > q2
            rej["johnson"][i] = abs(a4.johnson((m - mu0)[None])[0]) > crit
            rej["johnson_w"][i] = abs(johnson_weighted(m[None], W[None], mu0)[0]) > crit
            wh[i] = core.shape_stats(m, W)[1] > thr[str(C)]["s1_abs_skew"]["threshold"]
        r = {k: float(v[avail].mean()) if k in ("note_t", "percentile") else float(v.mean()) for k, v in rej.items()}
        r["note_t_verdict_rate"] = float(avail.mean())
        r["note_t_neg_share"] = float((rej["note_t"] & neg).sum() / max(1, rej["note_t"].sum()))
        tv = avail
        r["s1_withhold_rate"] = float(wh.mean())
        r["t_rate_withheld"] = float(rej["note_t"][tv & wh].mean()) if (tv & wh).any() else None
        r["t_rate_let_through"] = float(rej["note_t"][tv & ~wh].mean()) if (tv & ~wh).any() else None
        r["n_withheld"], r["n_let_through"] = int((tv & wh).sum()), int((tv & ~wh).sum())
        out[f"C{C}"] = r
        print(C, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "x3.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("test", choices=["x1", "x2", "x3"])
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    {"x1": lambda: run_x1(a.workers), "x2": run_x2, "x3": run_x3}[a.test]()
