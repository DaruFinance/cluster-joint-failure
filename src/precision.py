"""Precision pass (descriptive, after Amendment 4; not a pre-specified test).

    python src/precision.py --workers 24

1. Cells of the 474-cell grid where any of the four joint estimators (percentile, t, two-way, wild)
   has a rate in [0.07, 0.15] are extended to 2,400 replications (weight-block cells that already
   hold 3,600 keep them). New replications follow the sweep's seed rule SeedSequence([20, cell_id, rep]).
2. Every replication of every cell gets the percentile interval with 999 resamples, from the same
   bootstrap seed; its first 400 resamples are the sweep's.
Fence: on every stored replication the recomputed percentile-400, t, two-way and wild verdicts must
equal the stored ones; mismatches are counted and reported, never silently replaced.

The exact wild p (C <= 24) is computed by a meet-in-the-middle count over the two halves of the
sign vector, which gives the same count as the library's full enumeration; the 1e-9 slack on the
target is the library's. C = 30 and 50 call the library function itself.
Writes results/precision/cell_<id>.npz and results/precision/summary.json.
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
import core  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "precision"
JOINT = ["percentile", "t", "two_way", "wild"]
TARGET_REPS = 2400


def _half_sums(c):
    n = c.size
    bits = np.arange(n)
    rows = np.arange(2 ** n)
    signs = ((rows[:, None] >> bits) & 1) * 2.0 - 1.0
    return signs @ c


def wild_exact_hits(contrib):
    total = contrib.sum()
    target = abs(total) * (1.0 - 1e-9)
    n = contrib.size
    k = n // 2
    a = _half_sums(contrib[:k])
    b = np.sort(_half_sums(contrib[k:]))
    # count pairs with a + b >= target or a + b <= -target
    hi = b.size - np.searchsorted(b, target - a, side="left")
    lo = np.searchsorted(b, -target - a, side="right")
    return int(hi.sum() + lo.sum()), 2 ** n


def selected_cells(cells):
    out = {}
    for c in cells:
        if any(c[f"{e}_rate"] is not None and 0.07 <= c[f"{e}_rate"] <= 0.15 for e in JOINT):
            out[c["cell_id"]] = max(c["reps"], TARGET_REPS)
        else:
            out[c["cell_id"]] = c["reps"]
    return out


def run_cell(args):
    cell, R = args
    cid, C = cell["cell_id"], cell["C"]
    with np.load(RES / "reps" / f"cell_{cid}.npz") as f:
        stored = {k: f[k].copy() for k in ("percentile_avail", "percentile_reject", "t_avail", "t_reject",
                                            "two_way_avail", "two_way_reject", "wild_avail", "wild_reject",
                                            "point", "cluster_means", "cluster_weights")}
    R0 = stored["point"].size
    arr = {f"{e}_{x}": np.zeros(R, bool) for e in JOINT + ["percentile999"] for x in ("avail", "reject")}
    arr["point"] = np.zeros(R)
    arr["cluster_means"] = np.zeros((R, C))
    arr["cluster_weights"] = np.zeros((R, C))
    mism = {e: 0 for e in JOINT}
    date_idx = (np.arange(C * core.PER_CLUSTER) // C) % core.N_DATES
    for r in range(R):
        rng = np.random.default_rng(np.random.SeedSequence([core.BASE_SEED, cid, r]))
        v, w, ids, dates = core.draw_panel(rng, cell)
        bseed = int(rng.integers(2 ** 31))
        m, W = core.cluster_summaries(v, w, C)
        tot = W.sum()
        point = float((v * w).sum() / w.sum())
        # one-way pieces, as cluster_bootstrap computes them
        contrib = W * (m - point) / tot
        se = math.sqrt((contrib ** 2).sum() * C / (C - 1))
        ke = core.effective_clusters(W)
        df = (max(1, int(math.floor(ke))) - 1)
        tc = core.t_crit_95(df)
        testable = bool(np.isfinite(se) and se > 0 and ke >= core.MIN_CLUSTERS)
        brng = np.random.default_rng(bseed)
        idx = np.stack([brng.integers(0, C, C) for _ in range(999)])
        Wb = W[idx]
        draws = (Wb * m[idx]).sum(1) / Wb.sum(1)
        for name, d in (("percentile", draws[:400]), ("percentile999", draws)):
            lo, hi = np.percentile(d, [2.5, 97.5])
            arr[f"{name}_avail"][r] = testable
            arr[f"{name}_reject"][r] = testable and hi > lo and (lo > 0 or hi < 0)
        arr["t_avail"][r] = testable
        arr["t_reject"][r] = testable and (point - tc * se > 0 or point + tc * se < 0)
        two = core.cluster_bootstrap(v, w, ids, n_boot=1, seed=bseed, cluster_b=dates)
        arr["two_way_avail"][r] = bool(two["verdict_is_available"])
        arr["two_way_reject"][r] = bool(two["verdict_is_available"]) and bool(two["clears_zero"])
        wcontrib = W * m / tot
        if C <= 24:
            hits, n = wild_exact_hits(wcontrib)
            p = hits / n
        else:
            p = core.wild_cluster_p(v, w, ids, n_boot=core.N_WILD_RANDOM, seed=bseed)["p"]
        arr["wild_avail"][r] = bool(np.isfinite(p))
        arr["wild_reject"][r] = bool(np.isfinite(p) and p < core.NOMINAL)
        arr["point"][r] = point
        arr["cluster_means"][r], arr["cluster_weights"][r] = m, W
        if r < R0:
            for e in JOINT:
                if (arr[f"{e}_avail"][r] != stored[f"{e}_avail"][r]
                        or arr[f"{e}_reject"][r] != stored[f"{e}_reject"][r]):
                    mism[e] += 1
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"cell_{cid}.npz", **arr)
    row = dict(cell_id=cid, C=C, block=cell["block"], skew_label=cell["skew_label"], rho=cell["rho"],
               weight_skew=cell["weight_skew"], reps_stored=R0, reps=R, fence_mismatches=mism)
    for e in JOINT + ["percentile999"]:
        a, j = arr[f"{e}_avail"], arr[f"{e}_reject"]
        n, k = int(a.sum()), int(j.sum())
        row[f"{e}_n_verdict"], row[f"{e}_n_reject"] = n, k
        row[f"{e}_rate"] = k / n if n else None
        row[f"{e}_verdict_rate"] = n / R
        a0, j0 = a[:R0], j[:R0]
        row[f"{e}_rate_first_{R0}"] = int(j0.sum()) / int(a0.sum()) if a0.sum() else None
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--cells", type=str, default="")
    a = ap.parse_args()
    cells = json.loads((RES / "cells.json").read_text())["cells"]
    reps = selected_cells(cells)
    jobs = [(c, reps[c["cell_id"]]) for c in cells]
    if a.cells:
        keep = {int(x) for x in a.cells.split(",")}
        jobs = [j for j in jobs if j[0]["cell_id"] in keep]
    jobs.sort(key=lambda j: -j[1] * (2 ** min(j[0]["C"], 24) / 1e4 + j[0]["C"]))
    rows = []
    with Pool(a.workers) as p:
        for i, row in enumerate(p.imap_unordered(run_cell, jobs)):
            rows.append(row)
            if sum(row["fence_mismatches"].values()):
                print("FENCE", row["cell_id"], row["fence_mismatches"], flush=True)
            if i % 20 == 0:
                print(i, "of", len(jobs), flush=True)
    rows.sort(key=lambda r: r["cell_id"])
    if not a.cells:
        (OUT / "summary.json").write_text(json.dumps(dict(
            note="descriptive precision pass after Amendment 4", target_reps=TARGET_REPS,
            n_extended=sum(1 for c in cells if reps[c["cell_id"]] > c["reps"]),
            fence_mismatches={e: sum(r["fence_mismatches"][e] for r in rows) for e in JOINT},
            cells=rows), indent=1))
    print("fence total", {e: sum(r["fence_mismatches"][e] for r in rows) for e in JOINT})


if __name__ == "__main__":
    main()
