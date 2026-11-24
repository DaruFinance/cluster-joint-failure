"""Part 2: thresholds, false-withhold, detection (Amendment 2 B7 and B9).

    python src/analyse.py        # needs results/cells.json, results/reps/, results/calibration.npz

Readings of the locked decisions that the code has to make explicit, fixed
here before any sweep result exists:
- "Failing cells" are taken from the whole 474-cell grid (main and weight
  blocks), as B9 says "each jointly failing cell"; detection is also broken
  down by block. Thresholds are the weight-1.0 calibration thresholds for
  every cell (B9 transport check).
- The headline false-withhold rate is the one measured on the main grid's
  skewness-0 cells pooled over every C (B9); per-C rates are reported too.
- A withhold is stat > threshold, with S2 = inf counted as above.
- Pooled detection SE: sqrt(sum p_i (1 - p_i) / n_i) / k over the k cells.

Writes results/thresholds.json, results/shape_table.{json,csv,md},
results/failing_cells.json.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
CAL_COLS = ["skew_signed"] + core.STATS
DEFINITIONS = {
    "primary_0.10": dict(cut=0.10, strict=False),
    "cut_0.15": dict(cut=0.15, strict=False),
    "cut_0.20": dict(cut=0.20, strict=False),
    "strict_0.10": dict(cut=0.10, strict=True),
}
JOINT = ["percentile", "t", "two_way", "wild"]


def threshold(values):
    """Smallest observed v with share(values > v) <= 0.05."""
    v = np.sort(np.asarray(values, dtype=float))
    n = v.size
    uniq = np.unique(v)
    above = n - np.searchsorted(v, uniq, side="right")
    ok = uniq[above / n <= 0.05]
    return float(ok[0])


def fails(cell, cut, strict):
    for e in JOINT:
        if cell[f"{e}_verdict_rate"] < 0.5 or cell[f"{e}_rate"] is None:
            return False
        rate = cell[f"{e}_rate"]
        if strict:
            rate = rate - 1.959964 * cell[f"{e}_se"]
        if not rate > cut:
            return False
    return True


def pooled(ps, ns):
    ps, ns = np.asarray(ps, float), np.asarray(ns, float)
    if ps.size == 0:
        return None, None, 0
    return float(ps.mean()), float(math.sqrt((ps * (1 - ps) / ns).sum()) / ps.size), int(ps.size)


def main():
    meta_cells = json.loads((RES / "cells.json").read_text())
    cells = meta_cells["cells"]
    cal = np.load(RES / "calibration.npz")

    # thresholds and pooling check
    thr, pool_check = {}, []
    for C in core.CS:
        blocks = [cal[f"C{C}_rho{ri}"] for ri in range(len(core.RHOS))]
        allv = np.vstack(blocks)
        thr[C] = {}
        for j, s in enumerate(core.STATS, start=1):
            t = threshold(allv[:, j])
            thr[C][s] = dict(threshold=t, calibration_withhold=float((allv[:, j] > t).mean()),
                             n_calibration=int(allv.shape[0]))
            for ri, b in enumerate(blocks):
                fw = float((b[:, j] > t).mean())
                pool_check.append(dict(C=C, stat=s, rho=core.RHOS[ri], withhold_rate=fw,
                                       material=bool(abs(fw - 0.05) > 0.02),
                                       own_q95=float(np.quantile(b[:, j], 0.95))))

    reps = {}

    def rep(cid):
        if cid not in reps:
            with np.load(RES / "reps" / f"cell_{cid}.npz") as f:
                reps[cid] = {k: f[k] for k in core.STATS + ["t_avail", "t_reject"]}
        return reps[cid]

    def withheld(cell, s):
        return rep(cell["cell_id"])[s] > thr[cell["C"]][s]["threshold"]

    # false-withhold
    fw = {}
    for s in core.STATS:
        out = {}
        for block in ("main", "weight"):
            ctrl = [c for c in cells if c["block"] == block and c["skew_label"] == "0"]
            k = sum(int(withheld(c, s).sum()) for c in ctrl)
            n = sum(c["reps_run"] for c in ctrl)
            per_C = {}
            for C in sorted({c["C"] for c in ctrl}):
                cc = [c for c in ctrl if c["C"] == C]
                kk = sum(int(withheld(c, s).sum()) for c in cc)
                nn = sum(c["reps_run"] for c in cc)
                per_C[C] = dict(rate=kk / nn, n=nn)
            if block == "weight":
                per_ws = {}
                for ws in sorted({c["weight_skew"] for c in ctrl}):
                    cc = [c for c in ctrl if c["weight_skew"] == ws]
                    kk = sum(int(withheld(c, s).sum()) for c in cc)
                    nn = sum(c["reps_run"] for c in cc)
                    per_ws[ws] = dict(rate=kk / nn, n=nn)
                out["weight_by_weight_skew"] = per_ws
            out[block] = dict(rate=k / n, se=math.sqrt((k / n) * (1 - k / n) / n), n=n, per_C=per_C)
        fw[s] = out

    # failing cells and detection
    table, failing_out = {}, {}
    for dname, d in DEFINITIONS.items():
        fcells = [c for c in cells if fails(c, d["cut"], d["strict"])]
        failing_out[dname] = [c["cell_id"] for c in fcells]
        table[dname] = {}
        for s in core.STATS:
            per = []
            for c in fcells:
                wh = withheld(c, s)
                r = rep(c["cell_id"])
                through = (~wh) & r["t_avail"]
                per.append(dict(cell_id=c["cell_id"], C=c["C"], skew_label=c["skew_label"], rho=c["rho"],
                                block=c["block"], weight_skew=c["weight_skew"], n=c["reps_run"],
                                detection=float(wh.mean()),
                                t_rate_all=c["t_rate"],
                                t_rate_let_through=(float((r["t_reject"] & through).sum() / through.sum())
                                                    if through.sum() else None)))
            m, se, k = pooled([p["detection"] for p in per], [p["n"] for p in per])
            by = {}
            for key in ("skew_label", "C", "block"):
                by[key] = {}
                for val in sorted({p[key] for p in per}, key=lambda x: (str(type(x)), x)):
                    pp = [p for p in per if p[key] == val]
                    mm, ss, kk = pooled([p["detection"] for p in pp], [p["n"] for p in pp])
                    by[key][str(val)] = dict(detection=mm, se=ss, n_cells=kk)
            fw_main = fw[s]["main"]["rate"]
            table[dname][s] = dict(
                n_failing_cells=k, detection=m, detection_se=se, by=by,
                false_withhold_main=fw_main, false_withhold_main_se=fw[s]["main"]["se"],
                meets_spec_bar=bool(m is not None and m >= 0.80 and fw_main < 0.10),
                mean_t_rate_failing=(float(np.mean([p["t_rate_all"] for p in per])) if per else None),
                mean_t_rate_let_through=(float(np.mean([p["t_rate_let_through"] for p in per
                                                        if p["t_rate_let_through"] is not None]))
                                         if per else None),
                cells=per)

    RES.joinpath("thresholds.json").write_text(json.dumps(
        dict(thresholds=thr, pooling_check=pool_check,
             material_pooling_differences=[p for p in pool_check if p["material"]]), indent=1))
    RES.joinpath("failing_cells.json").write_text(json.dumps(failing_out, indent=1))
    RES.joinpath("shape_table.json").write_text(json.dumps(dict(false_withhold=fw, detection=table), indent=1))

    # flat table: one row per candidate (primary definition), detection by skew level
    skew_labels = [lab for lab, _, _ in core.SKEWS if lab != "0"]
    rows = []
    for s in core.STATS:
        t = table["primary_0.10"][s]
        row = {"candidate": s,
               **{f"threshold_C{C}": thr[C][s]["threshold"] for C in core.CS},
               "false_withhold": fw[s]["main"]["rate"], "false_withhold_se": fw[s]["main"]["se"],
               "detection_all_failing": t["detection"], "detection_se": t["detection_se"],
               "n_failing_cells": t["n_failing_cells"], "meets_bar": t["meets_spec_bar"]}
        for lab in skew_labels:
            b = t["by"]["skew_label"].get(lab)
            row[f"detection_skew_{lab}"] = None if b is None else b["detection"]
            row[f"n_cells_skew_{lab}"] = 0 if b is None else b["n_cells"]
        rows.append(row)
    with open(RES / "shape_table.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    def f(x, d=3):
        return "-" if x is None else f"{x:.{d}f}"

    md = ["# Shape-statistic table (primary failure definition: all four > 0.10)", ""]
    md.append("| candidate | false-withhold (main, SE) | detection all failing (SE) | "
              + " | ".join(f"skew {lab}" for lab in skew_labels) + " | meets bar |")
    md.append("|---|---|---|" + "---|" * len(skew_labels) + "---|")
    for r in rows:
        md.append(f"| {r['candidate']} | {f(r['false_withhold'])} ({f(r['false_withhold_se'])}) | "
                  f"{f(r['detection_all_failing'])} ({f(r['detection_se'])}), {r['n_failing_cells']} cells | "
                  + " | ".join(f"{f(r[f'detection_skew_{lab}'])} [{r[f'n_cells_skew_{lab}']}]" for lab in skew_labels)
                  + f" | {r['meets_bar']} |")
    md += ["", "Thresholds per C (withhold when stat > threshold):", "",
           "| candidate | " + " | ".join(f"C={C}" for C in core.CS) + " |",
           "|---|" + "---|" * len(core.CS)]
    for r in rows:
        md.append(f"| {r['candidate']} | " + " | ".join(f(r[f'threshold_C{C}']) for C in core.CS) + " |")
    md += ["", "Sensitivity (detection over failing cells / number of failing cells):", "",
           "| candidate | " + " | ".join(DEFINITIONS) + " |", "|---|" + "---|" * len(DEFINITIONS)]
    for s in core.STATS:
        md.append(f"| {s} | " + " | ".join(
            f"{f(table[d][s]['detection'])} / {table[d][s]['n_failing_cells']}" for d in DEFINITIONS) + " |")
    RES.joinpath("shape_table.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
