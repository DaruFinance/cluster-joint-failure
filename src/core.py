"""Shared pieces: the pinned estimators, the grid, one replication, one cell.

Everything follows decisions/amendment_2.md. The estimators and the panel
generator are imported unchanged from crypto-adverse-selection at the commit
pinned below; the two source files are hash-checked on import so a different
checkout cannot be used silently.
"""

from __future__ import annotations

import hashlib
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

REPO = Path(os.environ.get("CAS_REPO", "/mnt/e/STUDIES/crypto-adverse-selection"))
REPO_COMMIT = "64334eabc9ce9418a0146a667e9ec4a11b54c042"
# sha256 of the two imported files at REPO_COMMIT (git show <commit>:<path>).
PINNED_FILES_PATH = Path(__file__).with_name("pinned_files.json")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_pins():
    import json
    pins = json.loads(PINNED_FILES_PATH.read_text())
    for rel, want in pins.items():
        got = _sha256(REPO / rel)
        if got != want:
            raise SystemExit(f"{rel} sha256 {got} != pinned {want}: wrong repo checkout")
    return pins


PINS = _check_pins()
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "reproduce" / "analysis"))

from makercex.inference import (cluster_bootstrap, two_way_se,  # noqa: E402
                                wild_cluster_p, effective_clusters, t_crit_95,
                                MIN_CLUSTERS)
from interval_coverage import panel, assert_crossed  # noqa: E402

NOMINAL = 0.05
N_DATES = 12
PER_CLUSTER = 12
N_BOOT = 400
N_WILD_RANDOM = 4096
BASE_SEED = 20
CALIB_SEED = 10000

# Amendment 1 A1: (label, target skewness, lognormal sigma); 0 = Gaussian.
SKEWS = [("0", 0.0, 0.0), ("0.5", 0.5, 0.164055), ("1", 1.0, 0.314264),
         ("2", 2.0, 0.551384), ("4", 4.0, 0.832555), ("6", 6.0, 0.988859),
         ("8", 8.0, 1.091055), ("11.16", None, 1.2), ("414.36", None, 2.0)]
RHOS = [0.5, 1.0, 2.0, 4.0, 16.0, 94.0]
CS = [5, 8, 11, 13, 20, 30, 50]
WEIGHT_BLOCK = dict(weight_skews=[1.5, 2.5, 3.5],
                    skew_labels=["0", "4", "11.16", "414.36"],
                    rhos=[16.0, 94.0], cs=[8, 13, 20, 50])
WEIGHT_BLOCK_REPS = {1.5: 600, 2.5: 1800, 3.5: 3600}
MAIN_REPS = 600

ESTIMATORS = ["percentile", "t", "two_way", "cgm", "wild", "wild_gated"]
STATS = ["s1_abs_skew", "s2_max_median", "s3_median_side", "s4_heavy_weight"]


def lognormal_skewness(sigma: float) -> float:
    e = math.exp(sigma * sigma)
    return (e + 2.0) * math.sqrt(e - 1.0)


def lognormal_sd(sigma: float) -> float:
    e = math.exp(sigma * sigma)
    return math.sqrt((e - 1.0) * e)


def cluster_effect_scale(sigma: float, rho: float) -> float:
    """The repo panel()'s `cluster_effect` giving unit-variance shape x rho/sqrt(12)."""
    target_sd = rho / math.sqrt(PER_CLUSTER)
    return target_sd if sigma == 0 else target_sd / lognormal_sd(sigma)


def build_grid():
    cells = []
    for C in CS:
        for lab, _, sigma in SKEWS:
            for rho in RHOS:
                cells.append(dict(block="main", C=C, skew_label=lab, sigma=sigma,
                                  rho=rho, weight_skew=1.0, reps=MAIN_REPS))
    sk = {lab: sigma for lab, _, sigma in SKEWS}
    for ws in WEIGHT_BLOCK["weight_skews"]:
        for C in WEIGHT_BLOCK["cs"]:
            for lab in WEIGHT_BLOCK["skew_labels"]:
                for rho in WEIGHT_BLOCK["rhos"]:
                    cells.append(dict(block="weight", C=C, skew_label=lab,
                                      sigma=sk[lab], rho=rho, weight_skew=ws,
                                      reps=WEIGHT_BLOCK_REPS[ws]))
    for i, c in enumerate(cells):
        c["cell_id"] = i
        c["skewness"] = 0.0 if c["sigma"] == 0 else lognormal_skewness(c["sigma"])
        c["cluster_effect"] = cluster_effect_scale(c["sigma"], c["rho"])
        c["effect_sd"] = c["rho"] / math.sqrt(PER_CLUSTER)
    return cells


def cluster_index(C: int) -> np.ndarray:
    # panel() labels row i with cluster i % C and date (i // C) % n_dates.
    return np.arange(C * PER_CLUSTER) % C


def cluster_summaries(values, weights, C):
    k = cluster_index(C)
    W = np.bincount(k, weights=weights, minlength=C)
    m = np.bincount(k, weights=values * weights, minlength=C) / W
    return m, W


def shape_stats(m, W):
    """B8: S1 |skewness|, S2 max/median, S3 median-side share, S4 heavy-side weight share."""
    d = m - m.mean()
    sd = d.std(ddof=1)
    skew = float((d ** 3).mean() / sd ** 3) if sd > 0 else float("nan")
    ad = np.abs(d)
    med_ad = float(np.median(ad))
    s2 = float(ad.max() / med_ad) if med_ad > 0 else float("inf")
    s3 = float(np.mean(np.sign(d) == np.sign(np.median(d))))
    med = float(np.median(m))
    heavy = m > med if m.mean() >= med else m < med
    s4 = float(W[heavy].sum() / W.sum())
    return skew, abs(skew), s2, s3, s4


def draw_panel(rng, cell):
    return panel(rng, n_clusters=cell["C"], per_cluster=PER_CLUSTER,
                 weight_skew=cell["weight_skew"], cluster_effect=cell["cluster_effect"],
                 n_dates=N_DATES, effect_sigma=cell["sigma"])


def _width(iv):
    if iv is None:
        return float("nan")
    lo, hi = iv
    return float(hi - lo) if np.isfinite(lo) and np.isfinite(hi) else float("nan")


def one_replication(cell, rep, seed_mode="amendment2"):
    """Run every estimator and shape statistic on one panel.

    seed_mode "repo" reproduces the repo's size() seeding exactly (panel
    default_rng(20 + rep), bootstrap seed = rep, wild default seed and n_boot)
    and is used only as a fence against the repo's own results.
    """
    C = cell["C"]
    if seed_mode == "repo":
        rng = np.random.default_rng(BASE_SEED + rep)
    else:
        rng = np.random.default_rng(np.random.SeedSequence([BASE_SEED, cell["cell_id"], rep]))
    v, w, ids, dates = draw_panel(rng, cell)
    if rep == 0:
        assert_crossed(ids, dates, C, N_DATES)
    if seed_mode == "repo":
        bseed, wild_kw = rep, {}
    else:
        bseed = int(rng.integers(2 ** 31))
        wild_kw = dict(n_boot=N_WILD_RANDOM, seed=bseed)

    out = {}
    one = cluster_bootstrap(v, w, ids, n_boot=N_BOOT, seed=bseed)
    a1 = bool(one["verdict_is_available"])
    out["percentile"] = (a1, a1 and bool(one["clears_zero_percentile"]), _width(one["ci95"]) if a1 else np.nan)
    out["t"] = (a1, a1 and bool(one["clears_zero"]), _width(one["ci95_t"]) if a1 else np.nan)

    two = cluster_bootstrap(v, w, ids, n_boot=N_BOOT, seed=bseed, cluster_b=dates)
    a2 = bool(two["verdict_is_available"])
    iv2 = two["ci95_t_two_way"] if two["verdict_is_two_way"] else two["ci95_t"]
    out["two_way"] = (a2, a2 and bool(two["clears_zero"]), _width(iv2) if a2 else np.nan)

    tw = two_way_se(v, w, ids, dates)
    k = cluster_index(C)
    neff_a = effective_clusters(np.bincount(k, weights=w, minlength=C))
    date_idx = (np.arange(C * PER_CLUSTER) // C) % N_DATES
    neff_b = effective_clusters(np.bincount(date_idx, weights=w, minlength=N_DATES))
    neff_min = min(neff_a, neff_b)
    se = tw["se_two_way"]
    a3 = bool(np.isfinite(se) and se > 0 and np.isfinite(neff_min) and neff_min >= MIN_CLUSTERS)
    if a3:
        tc = t_crit_95(int(math.floor(neff_min)) - 1)
        out["cgm"] = (True, bool(abs(tw["point"]) > tc * se), 2.0 * tc * se)
    else:
        out["cgm"] = (False, False, np.nan)

    wp = wild_cluster_p(v, w, ids, **wild_kw)
    a4 = bool(np.isfinite(wp["p"]))
    rej4 = a4 and wp["p"] < NOMINAL
    out["wild"] = (a4, bool(rej4), np.nan)
    a5 = a4 and np.isfinite(one["n_effective_clusters"]) and one["n_effective_clusters"] >= MIN_CLUSTERS
    out["wild_gated"] = (bool(a5), bool(a5 and rej4), np.nan)

    m, W = cluster_summaries(v, w, C)
    skew, s1, s2, s3, s4 = shape_stats(m, W)
    extra = dict(point=float(one["point"]), kish_clusters=float(neff_a), kish_dates=float(neff_b),
                 wild_p=float(wp["p"]), wild_min_p=float(wp["smallest_attainable_p"]),
                 skew_signed=skew, s1_abs_skew=s1, s2_max_median=s2, s3_median_side=s3,
                 s4_heavy_weight=s4, m=m, W=W)
    return out, extra


def wilson(k, n, z=1.959964):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def run_cell(cell, seed_mode="amendment2", reps=None):
    """Returns (summary dict, per-replication arrays dict)."""
    reps = cell["reps"] if reps is None else reps
    arr = {f"{e}_{f}": np.zeros(reps, dtype=bool if f != "width" else float)
           for e in ESTIMATORS for f in ("avail", "reject", "width")}
    ex_keys = ["point", "kish_clusters", "kish_dates", "wild_p", "wild_min_p",
               "skew_signed"] + STATS
    for kx in ex_keys:
        arr[kx] = np.zeros(reps)
    arr["cluster_means"] = np.zeros((reps, cell["C"]))
    arr["cluster_weights"] = np.zeros((reps, cell["C"]))
    arr["percentile_zero_width"] = np.zeros(reps, dtype=bool)
    for r in range(reps):
        out, extra = one_replication(cell, r, seed_mode)
        for e, (a, rj, wd) in out.items():
            arr[f"{e}_avail"][r] = a
            arr[f"{e}_reject"][r] = rj
            arr[f"{e}_width"][r] = wd
        for kx in ex_keys:
            arr[kx][r] = extra[kx]
        arr["cluster_means"][r] = extra["m"]
        arr["cluster_weights"][r] = extra["W"]
        arr["percentile_zero_width"][r] = out["percentile"][0] and not out["percentile"][2] > 0
    summ = dict(cell)
    summ["reps_run"] = reps
    for e in ESTIMATORS:
        a, rj, wd = arr[f"{e}_avail"], arr[f"{e}_reject"], arr[f"{e}_width"]
        n, k = int(a.sum()), int(rj.sum())
        p = k / n if n else None
        lo, hi = wilson(k, n)
        summ[f"{e}_n_verdict"] = n
        summ[f"{e}_n_reject"] = k
        summ[f"{e}_rate"] = p
        summ[f"{e}_se"] = math.sqrt(p * (1 - p) / n) if n else None
        summ[f"{e}_wilson_lo"] = lo if n else None
        summ[f"{e}_wilson_hi"] = hi if n else None
        if n and e not in ("wild", "wild_gated"):
            assert np.isfinite(wd[a]).all(), (cell["cell_id"], e, "NaN width on a verdict")
        summ[f"{e}_verdict_rate"] = n / reps
        summ[f"{e}_uncond_rate"] = k / reps
        summ[f"{e}_mean_width"] = float(np.nanmean(wd[a])) if n and e not in ("wild", "wild_gated") else None
    summ["percentile_zero_width_verdicts"] = int(arr["percentile_zero_width"].sum())
    summ["wild_smallest_attainable_p"] = float(np.nanmax(arr["wild_min_p"]))
    summ["wild_cannot_reject_by_construction"] = bool(np.nanmin(arr["wild_min_p"]) >= NOMINAL)
    return summ, arr


def calibration_stats(C, rho_index, rep):
    """B9 calibration panel: Gaussian control, weight skew 1.0. Shape statistics only."""
    rho = RHOS[rho_index]
    cell = dict(C=C, weight_skew=1.0, sigma=0.0, cluster_effect=cluster_effect_scale(0.0, rho))
    rng = np.random.default_rng(np.random.SeedSequence([CALIB_SEED, C, rho_index, rep]))
    v, w, ids, dates = draw_panel(rng, cell)
    m, W = cluster_summaries(v, w, C)
    return shape_stats(m, W)
