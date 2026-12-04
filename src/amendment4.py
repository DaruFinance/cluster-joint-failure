"""Amendment 4: T2 (mechanism), T3 (repair methods with a power arm), T5 (regression slope).

    python src/amendment4.py t2
    python src/amendment4.py t3 --workers 12
    python src/amendment4.py t5 --workers 12

Every quantity for a weighted mean or a WLS slope on a cluster-level regressor depends on the
data only through the cluster means m_c and cluster weight totals W_c, so T2 and T3 read the
sweep's stored m and W (results/reps) and T5 reduces its fresh panels to them. T2 checks that
replayed panels reproduce the stored m exactly before using the replayed lognormal draws.

Readings the code has to make explicit (fixed before any output exists):
- Symmetric bootstrap p-value: share of |t*| >= |t| over the 999 draws; reject when p < 0.05.
  Ties count as hits with the library's 1e-9 relative slack (draws giving every cluster the same
  weight reproduce |t| exactly; without the slack rounding decided them; fixed 4 Dec after the check).
- Johnson's t uses the cluster means m_c of B8 (weighted within a cluster), unweighted across clusters.
- "A majority at skewness 4 to 11.16" pools the failing cells of those four levels.
- Percentile-t: t* = (b* - b) / se*; resamples with se* = 0 are dropped; reject when
  b / se lies outside the 2.5% and 97.5% quantiles of t* (numpy default interpolation).
- CR1 for a weighted mean has k = 1, so its factor is G/(G-1); for the slope k = 2.
- The note's t on the slope uses the same CR1 SE; it differs from CR1 with G-1 only in its
  degrees of freedom (Kish count of W, floor minus one) and its abstention below 5.
- Bell-McCaffrey degrees of freedom use the identity working model in the weighted space.
Writes results/amendment4/.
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
from scipy.stats import t as tdist  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "amendment4"
NB = 999
T3_METHODS = ["cr1_g1", "cr2_bm", "pct_t", "wild_mammen", "wild_webb", "johnson"]
ARMS = ["null", "plus", "minus"]
SQ5 = math.sqrt(5.0)
MAMMEN = np.array([-(SQ5 - 1) / 2, (SQ5 + 1) / 2])
MAMMEN_P = np.array([(SQ5 + 1) / (2 * SQ5), (SQ5 - 1) / (2 * SQ5)])
WEBB = np.array([-math.sqrt(1.5), -1.0, -math.sqrt(0.5), math.sqrt(0.5), 1.0, math.sqrt(1.5)])


def cells():
    return {c["cell_id"]: c for c in json.loads((RES / "cells.json").read_text())["cells"]}


def failing():
    return json.loads((RES / "failing_cells.json").read_text())["primary_0.10"]


def thresholds():
    t = json.loads((RES / "thresholds.json").read_text())["thresholds"]
    return {int(C): v["s1_abs_skew"]["threshold"] for C, v in t.items()}


# ---------- estimators on cluster summaries; m, W of shape (R, C) ----------

def wmean(m, W):
    return (W * m).sum(-1) / W.sum(-1)


def cr1_se(m, W, b=None):
    C = m.shape[-1]
    b = wmean(m, W) if b is None else b
    s = W * (m - b[..., None])
    return np.sqrt((s ** 2).sum(-1) * C / (C - 1)) / W.sum(-1)


def kish(W):
    return W.sum(-1) ** 2 / (W ** 2).sum(-1)


def cr2_bm(m, W):
    tot = W.sum(-1, keepdims=True)
    h = W / tot
    b = wmean(m, W)
    s = W * (m - b[:, None])
    se = np.sqrt((s ** 2 / (1 - h)).sum(-1)) / tot[:, 0]
    df = 1.0 / _tr_m2(h)
    return b, se, df


def _tr_m2(h):
    """tr(M^2) for M = (diag(h) - h h') / sqrt((1-h)(1-h)'), batched over leading axes."""
    M = (np.eye(h.shape[-1]) * h[..., None] - h[..., :, None] * h[..., None, :])
    M = M / np.sqrt((1 - h)[..., :, None] * (1 - h)[..., None, :])
    return (M ** 2).sum((-1, -2))


def johnson(x):
    n = x.shape[-1]
    xb = x.mean(-1)
    d = x - xb[:, None]
    s2 = (d ** 2).sum(-1) / (n - 1)
    mu3 = (d ** 3).mean(-1)
    t1 = (xb + mu3 / (6 * s2 * n) + mu3 / (3 * s2 ** 2) * xb ** 2) / np.sqrt(s2 / n)
    return t1


def note_t_reject(b, se, W, one_sided=False):
    """The note's t: Kish df (floor minus one), abstains below 5; table critical value as in the repo."""
    ke = kish(W)
    avail = np.isfinite(se) & (se > 0) & (ke >= core.MIN_CLUSTERS)
    rej = np.zeros(b.shape, bool)
    for i in np.flatnonzero(avail):
        df = max(1, int(math.floor(ke[i]))) - 1
        if one_sided:
            rej[i] = b[i] / se[i] > tdist.ppf(0.95, df)
        else:
            rej[i] = abs(b[i]) > core.t_crit_95(df) * se[i]
    return avail, rej


# ---------------------------------- T2 ----------------------------------

def t2_cell(cid):
    cell = cells()[cid]
    with np.load(RES / "reps" / f"cell_{cid}.npz") as f:
        m, W = f["cluster_means"], f["cluster_weights"]
        t_av, t_rj, point, s1 = f["t_avail"], f["t_reject"], f["point"], f["s1_abs_skew"]
    R, C, sig = m.shape[0], cell["C"], cell["sigma"]
    tail = np.zeros(R, bool)
    for r in range(R):
        rng = np.random.default_rng(np.random.SeedSequence([core.BASE_SEED, cid, r]))
        if r < 3:  # fence: the full replayed panel reproduces the stored cluster means
            v, w, _, _ = core.draw_panel(rng, cell)
            mm, WW = core.cluster_summaries(v, w, C)
            if not (np.array_equal(mm, m[r]) and np.array_equal(WW, W[r])):
                raise SystemExit(f"replayed panel differs from stored at cell {cid} rep {r}")
            rng = np.random.default_rng(np.random.SeedSequence([core.BASE_SEED, cid, r]))
        rng.standard_normal(core.N_DATES)
        L = rng.lognormal(0.0, sig, C)
        tail[r] = (np.log(L) / sig > sig).any()
    se = cr1_se(m, W)
    av_chk, rj_chk = note_t_reject(point, se, W)  # check of the summary-based t against the stored one
    mismatch = int((av_chk != t_av).sum() + (rj_chk != t_rj).sum())
    _, one = note_t_reject(point, se, W, one_sided=True)
    wh = s1 > thresholds()[C]
    out = dict(cell_id=cid, C=C, skew_label=cell["skew_label"], rho=cell["rho"], block=cell["block"], n=R,
               t_recompute_mismatches=mismatch)
    for g, mask in (("tail", tail), ("none", ~tail)):
        v = mask & t_av
        out[g] = dict(n_panels=int(mask.sum()), n_verdict=int(v.sum()), t_reject=int((v & t_rj).sum()),
                      t_reject_neg=int((v & t_rj & (point < 0)).sum()),
                      t_reject_pos=int((v & t_rj & (point > 0)).sum()),
                      one_sided_reject=int((v & one).sum()), s1_withheld=int((mask & wh).sum()))
    return out


def run_t2():
    fc = failing()
    with Pool(12) as p:
        rows = p.map(t2_cell, fc)
    G = {g: {k: sum(r[g][k] for r in rows) for k in rows[0][g]} for g in ("tail", "none")}
    rate = lambda g, k, d: G[g][k] / G[g][d] if G[g][d] else None  # noqa: E731
    elig_v = [r for r in rows if r["tail"]["n_verdict"] >= 30 and r["none"]["n_verdict"] >= 30]
    elig_p = [r for r in rows if r["tail"]["n_panels"] >= 30 and r["none"]["n_panels"] >= 30]
    cr = lambda r, g, k, d: r[g][k] / r[g][d]  # noqa: E731
    a_cells = sum(cr(r, "none", "t_reject", "n_verdict") > cr(r, "tail", "t_reject", "n_verdict") for r in elig_v)
    b_cells = sum(cr(r, "tail", "s1_withheld", "n_panels") > cr(r, "none", "s1_withheld", "n_panels") for r in elig_p)
    tot_v = G["tail"]["n_verdict"] + G["none"]["n_verdict"]
    one_pooled = (G["tail"]["one_sided_reject"] + G["none"]["one_sided_reject"]) / tot_v
    one_cell = [(r["tail"]["one_sided_reject"] + r["none"]["one_sided_reject"]) / max(1, r["tail"]["n_verdict"] + r["none"]["n_verdict"]) for r in rows]
    wh_tot = G["tail"]["s1_withheld"] + G["none"]["s1_withheld"]
    summ = dict(
        pooled=G,
        t_rate_none=rate("none", "t_reject", "n_verdict"), t_rate_tail=rate("tail", "t_reject", "n_verdict"),
        s1_rate_tail=rate("tail", "s1_withheld", "n_panels"), s1_rate_none=rate("none", "s1_withheld", "n_panels"),
        a_eligible_cells=len(elig_v), a_cells_none_higher=int(a_cells),
        b_eligible_cells=len(elig_p), b_cells_tail_higher=int(b_cells),
        withheld_share_tail=G["tail"]["s1_withheld"] / wh_tot,
        one_sided_pooled=one_pooled, one_sided_max_cell=max(one_cell),
        one_sided_cells_above_0_10=int(sum(x > 0.10 for x in one_cell)),
        t_recompute_mismatches=sum(r["t_recompute_mismatches"] for r in rows))
    a = (summ["t_rate_none"] >= 2 * summ["t_rate_tail"]) and a_cells >= 0.8 * len(elig_v)
    b = (summ["s1_rate_tail"] > summ["s1_rate_none"]) and b_cells >= 0.8 * len(elig_p) and summ["withheld_share_tail"] > 0.5
    c = one_pooled <= 0.05 and max(one_cell) <= 0.10
    summ["verdict"] = dict(a=bool(a), b=bool(b), c=bool(c))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "t2.json").write_text(json.dumps(dict(summary=summ, cells=rows), indent=1))
    print(json.dumps(summ, indent=1))


# ---------------------------------- T3 ----------------------------------

def _wild_t(sc_m, W, v, b, se):
    """Restricted wild bootstrap-t on a weighted mean; sc_m = cluster means under the data, v (B, C)."""
    C = W.size
    tot = W.sum()
    bs = (v * (W * sc_m)).sum(1) / tot
    res = W * (v * sc_m - bs[:, None])
    ses = np.sqrt((res ** 2).sum(1) * C / (C - 1)) / tot
    ts = bs / ses
    tt = b / se
    ok = np.isfinite(ts)
    return np.mean(np.abs(ts[ok]) >= abs(tt) * (1.0 - 1e-9)) < 0.05


def t3_cell(cid):
    cell = cells()[cid]
    with np.load(RES / "reps" / f"cell_{cid}.npz") as f:
        m, W = f["cluster_means"], f["cluster_weights"]
    R, C = m.shape
    b0 = wmean(m, W)
    s = b0.std(ddof=1)
    deltas = {"null": 0.0, "plus": 3 * s, "minus": -3 * s}
    crit = tdist.ppf(0.975, C - 1)
    rej = {f"{mt}_{a}": np.zeros(R, bool) for mt in T3_METHODS + ["note_t"] for a in ARMS}
    avail_note = None
    for a, d in deltas.items():
        md = m + d
        b = b0 + d
        se = cr1_se(md, W)
        rej[f"cr1_g1_{a}"] = np.abs(b) > crit * se
        bb, se2, df2 = cr2_bm(md, W)
        rej[f"cr2_bm_{a}"] = np.abs(bb) > tdist.ppf(0.975, df2) * se2
        rej[f"johnson_{a}"] = np.abs(johnson(md)) > crit
        avail_note, rej[f"note_t_{a}"] = note_t_reject(b, se, W)
    for r in range(R):
        Wr = W[r]
        g3 = np.random.default_rng(np.random.SeedSequence([30, cid, r, 3]))
        idx = g3.integers(0, C, (NB, C))
        Wb, mb = Wr[idx], m[r][idx]
        bs = (Wb * mb).sum(1) / Wb.sum(1)
        ses = np.sqrt(((Wb * (mb - bs[:, None])) ** 2).sum(1) * C / (C - 1)) / Wb.sum(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            ts = (bs - b0[r]) / ses
        ts = ts[np.isfinite(ts) & (ses > 0)]
        lo, hi = np.quantile(ts, [0.025, 0.975])
        se_r = cr1_se(m[r][None], Wr[None])[0]
        g4 = np.random.default_rng(np.random.SeedSequence([30, cid, r, 4]))
        vm = g4.choice(MAMMEN, size=(NB, C), p=MAMMEN_P)
        g5 = np.random.default_rng(np.random.SeedSequence([30, cid, r, 5]))
        vw = g5.choice(WEBB, size=(NB, C))
        for a, d in deltas.items():
            tt = (b0[r] + d) / se_r
            rej[f"pct_t_{a}"][r] = tt < lo or tt > hi
            rej[f"wild_mammen_{a}"][r] = _wild_t(m[r] + d, Wr, vm, b0[r] + d, se_r)
            rej[f"wild_webb_{a}"][r] = _wild_t(m[r] + d, Wr, vw, b0[r] + d, se_r)
    OUT.joinpath("t3").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "t3" / f"cell_{cid}.npz", note_t_avail=avail_note, **rej)
    row = dict(cell_id=cid, C=C, block=cell["block"], skew_label=cell["skew_label"], rho=cell["rho"],
               weight_skew=cell["weight_skew"], n=R, s=float(s), note_t_n_verdict=int(avail_note.sum()))
    for k, v in rej.items():
        if k.startswith("note_t"):
            row[k] = float(v[avail_note].mean()) if avail_note.any() else None
        else:
            row[k] = float(v.mean())
    return row


def run_t3(workers):
    cs = cells()
    order = sorted(cs, key=lambda i: -cs[i]["reps"] * cs[i]["C"])
    with Pool(workers) as p:
        rows = []
        for i, row in enumerate(p.imap_unordered(t3_cell, order)):
            rows.append(row)
            if i % 25 == 0:
                print(i, "cells done", flush=True)
    rows.sort(key=lambda r: r["cell_id"])
    fc = set(failing())
    rep = {}
    for mt in T3_METHODS:
        per = {}
        for r in rows:
            if r["cell_id"] not in fc:
                continue
            ok = r[f"{mt}_null"] <= 0.10 and (r[f"{mt}_plus"] + r[f"{mt}_minus"]) / 2 >= 0.50
            per.setdefault(r["skew_label"], []).append(bool(ok))
        rep[mt] = {k: dict(repaired=sum(v), n=len(v)) for k, v in per.items()}
    mid = ["4", "6", "8", "11.16"]
    best_mid = max(sum(rep[mt].get(k, {"repaired": 0})["repaired"] for k in mid) / sum(rep[mt].get(k, {"n": 0})["n"] for k in mid)
                   for mt in T3_METHODS)
    any414 = max(rep[mt]["414.36"]["repaired"] / rep[mt]["414.36"]["n"] for mt in T3_METHODS)
    verdict = dict(some_method_repairs_majority_4_to_11=bool(best_mid > 0.5),
                   no_method_repairs_majority_414=bool(any414 <= 0.5),
                   best_share_4_to_11=best_mid, best_share_414=any414)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "t3.json").write_text(json.dumps(dict(repairs=rep, verdict=verdict, cells=rows), indent=1))
    print(json.dumps(dict(repairs=rep, verdict=verdict), indent=1))


# ---------------------------------- T5 ----------------------------------

T5_CS, T5_SKEWS, T5_PI, T5_RHO = [8, 20, 50], ["0", "4", "414.36"], [0.5, 0.2], [16.0, 94.0]


def t5_grid():
    sk = {lab: sig for lab, _, sig in core.SKEWS}
    g = []
    for C in T5_CS:
        for lab in T5_SKEWS:
            for pi in T5_PI:
                for rho in T5_RHO:
                    g.append(dict(cell_index=len(g), C=C, skew_label=lab, sigma=sk[lab], pi=pi, rho=rho,
                                  n_treated=int(round(pi * C)), weight_skew=1.0,
                                  cluster_effect=core.cluster_effect_scale(sk[lab], rho)))
    return g


def slope_stats(m, W, D):
    """WLS slope on a cluster-level dummy, CR1 and CR2 SEs and the BM df, batched over rows of m, W."""
    G = m.shape[-1]
    N = G * core.PER_CLUSTER
    T = D.astype(bool)
    WT, WC = W[:, T].sum(1), W[:, ~T].sum(1)
    mT, mC = (W[:, T] * m[:, T]).sum(1) / WT, (W[:, ~T] * m[:, ~T]).sum(1) / WC
    beta = mT - mC
    psi = np.where(T, W * (m - mT[:, None]) / WT[:, None], -W * (m - mC[:, None]) / WC[:, None])
    se1 = np.sqrt((psi ** 2).sum(1) * G / (G - 1) * (N - 1) / (N - 2))
    h = np.where(T, W / WT[:, None], W / WC[:, None])
    se2 = np.sqrt((psi ** 2 / (1 - h)).sum(1))
    trT, trC = _tr_m2(h[:, T]), _tr_m2(h[:, ~T])
    df2 = (1 / WT + 1 / WC) ** 2 / (trT / WT ** 2 + trC / WC ** 2)
    return beta, se1, se2, df2


def t5_cell(cell):
    C, R = cell["C"], 600
    D = (np.arange(C) < cell["n_treated"]).astype(float)
    ms, Ws = np.zeros((R, C)), np.zeros((R, C))
    wild = np.zeros(R, bool)
    for r in range(R):
        rng = np.random.default_rng(np.random.SeedSequence([50, cell["cell_index"], r]))
        v, w, _, _ = core.draw_panel(rng, cell)
        ms[r], Ws[r] = core.cluster_summaries(v, w, C)
    beta, se1, se2, df2 = slope_stats(ms, Ws, D)
    for r in range(R):
        g = np.random.default_rng(np.random.SeedSequence([60, cell["cell_index"], r]))
        vv = g.integers(0, 2, (NB, C)) * 2.0 - 1.0
        a = (Ws[r] * ms[r]).sum() / Ws[r].sum()
        mstar = a + vv * (ms[r] - a)
        bs, s1s, _, _ = slope_stats(mstar, np.broadcast_to(Ws[r], mstar.shape).copy(), D)
        ts = bs / s1s
        ts = ts[np.isfinite(ts)]
        wild[r] = np.mean(np.abs(ts) >= abs(beta[r] / se1[r]) * (1.0 - 1e-9)) < 0.05
    cr1 = np.abs(beta) > tdist.ppf(0.975, C - 1) * se1
    cr2 = np.abs(beta) > tdist.ppf(0.975, df2) * se2
    av, nt = note_t_reject(beta, se1, Ws)
    row = dict(cell)
    row.update(cr1_g1=float(cr1.mean()), cr2_bm=float(cr2.mean()), wild_rademacher=float(wild.mean()),
               note_t=float(nt[av].mean()) if av.any() else None, note_t_n_verdict=int(av.sum()),
               bm_df_median=float(np.median(df2)))
    return row


def run_t5(workers):
    g = t5_grid()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "t5_grid.json").write_text(json.dumps(g, indent=1))
    with Pool(workers) as p:
        rows = p.map(t5_cell, g)
    by = {(r["C"], r["skew_label"], r["pi"], r["rho"]): r for r in rows}
    a = all(by[(C, s, 0.5, rho)]["cr1_g1"] <= 0.10 for C in T5_CS for s in ("4", "414.36") for rho in T5_RHO)
    b = all(by[(C, "414.36", 0.2, rho)]["cr1_g1"] - by[(C, "0", 0.2, rho)]["cr1_g1"] >= 0.05
            for C in T5_CS for rho in T5_RHO)
    (OUT / "t5.json").write_text(json.dumps(dict(verdict=dict(a=bool(a), b=bool(b)), cells=rows), indent=1))
    for r in rows:
        print(r["C"], r["skew_label"], r["pi"], r["rho"], *(round(r[k], 3) if r[k] is not None else None
                                                            for k in ("note_t", "cr1_g1", "cr2_bm", "wild_rademacher")))
    print("verdict", dict(a=a, b=b))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("test", choices=["t2", "t3", "t5"])
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    {"t2": run_t2, "t3": lambda: run_t3(a.workers), "t5": lambda: run_t5(a.workers)}[a.test]()
