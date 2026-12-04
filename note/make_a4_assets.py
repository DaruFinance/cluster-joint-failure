"""Tables and numbers for the Amendment 4 sections of the note, from the committed result files only.

    python note/make_a4_assets.py

Reads results/amendment4/{t2,t3,t5}.json, results/anchor.json, results/precision/summary.json,
results/cells.json, results/failing_cells.json, results/thresholds.json and results/reps/*.npz.
Writes note/tables/tab_{mech,repair,slope,anchor,failing_marked}.tex and note/tables/a4_numbers.txt.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import core  # noqa: E402

RES = ROOT / "results"
A4 = RES / "amendment4"
TAB = ROOT / "note" / "tables"
OUT = []


def say(*a):
    OUT.append(" ".join(str(x) for x in a))


def pooled_and_cellmean(ks, ns):
    """Pooled ratio with an SE clustered by cell, and the mean of cell rates with its SE."""
    ks, ns = np.asarray(ks, float), np.asarray(ns, float)
    keep = ns > 0
    ks, ns = ks[keep], ns[keep]
    G = ks.size
    p = ks.sum() / ns.sum()
    se_p = math.sqrt(((ks - p * ns) ** 2).sum() * G / (G - 1)) / ns.sum()
    r = ks / ns
    return p, se_p, r.mean(), r.std(ddof=1) / math.sqrt(G), G


def s1_split():
    cells = {c["cell_id"]: c for c in json.loads((RES / "cells.json").read_text())["cells"]}
    fc = json.loads((RES / "failing_cells.json").read_text())["primary_0.10"]
    thr = json.loads((RES / "thresholds.json").read_text())["thresholds"]
    wk, wn, lk, ln, ak, an = [], [], [], [], [], []
    for cid in fc:
        C = cells[cid]["C"]
        with np.load(RES / "reps" / f"cell_{cid}.npz") as f:
            av, rj, s1 = f["t_avail"], f["t_reject"], f["s1_abs_skew"]
        wh = s1 > thr[str(C)]["s1_abs_skew"]["threshold"]
        wk.append((wh & av & rj).sum()); wn.append((wh & av).sum())
        lk.append((~wh & av & rj).sum()); ln.append((~wh & av).sum())
        ak.append((av & rj).sum()); an.append(av.sum())
    for lab, k, n in (("withheld", wk, wn), ("let through", lk, ln), ("all", ak, an)):
        p, sp, m, sm, G = pooled_and_cellmean(k, n)
        say(f"S1 t-rate {lab}: pooled {p:.3f} (cell-clustered SE {sp:.3f}); cell mean {m:.3f} (SE {sm:.3f}) over {G} cells;"
            f" counts {int(sum(k))}/{int(sum(n))}")
    d = np.array(lk) / np.maximum(1, ln) - np.array(wk) / np.maximum(1, wn)
    ok = (np.array(ln) > 0) & (np.array(wn) > 0)
    say(f"S1 per-cell difference (let through minus withheld): mean {d[ok].mean():.3f} (SE {d[ok].std(ddof=1) / math.sqrt(ok.sum()):.3f}),"
        f" positive in {(d[ok] > 0).sum()} of {ok.sum()} cells")


def t2():
    d = json.loads((A4 / "t2.json").read_text())
    s, rows = d["summary"], d["cells"]
    lines = []
    for g, lab in (("none", "no draw above $\\sigma$"), ("tail", "a draw above $\\sigma$")):
        P = s["pooled"][g]
        p, sp, m, sm, G = pooled_and_cellmean([r[g]["t_reject"] for r in rows], [r[g]["n_verdict"] for r in rows])
        q, sq, mq, smq, _ = pooled_and_cellmean([r[g]["s1_withheld"] for r in rows], [r[g]["n_panels"] for r in rows])
        neg = P["t_reject_neg"] / P["t_reject"]
        o, so, _, _, _ = pooled_and_cellmean([r[g]["one_sided_reject"] for r in rows], [r[g]["n_verdict"] for r in rows])
        lines.append(f"{lab} & {P['n_panels']:,} & {p:.3f} ({sp:.3f}) & {m:.3f} ({sm:.3f}) & {neg:.3f} & {o:.3f} & {q:.3f} ({sq:.3f})\\\\")
        say(f"T2 {g}: panels {P['n_panels']} verdicts {P['n_verdict']} t {P['t_reject']} rate pooled {p:.4f} se {sp:.4f} cellmean {m:.4f} se {sm:.4f};"
            f" neg share {neg:.4f}; one-sided {o:.4f}; S1 withheld {q:.4f} se {sq:.4f} cellmean {mq:.4f}")
    (TAB / "tab_mech.tex").write_text("\n".join(lines) + "\n")
    say("T2 eligible (a) cells", s["a_eligible_cells"], "none higher in", s["a_cells_none_higher"],
        "| (b) eligible", s["b_eligible_cells"], "tail higher in", s["b_cells_tail_higher"],
        "| withheld share tail", round(s["withheld_share_tail"], 4),
        "| one-sided pooled", round(s["one_sided_pooled"], 4), "max cell", round(s["one_sided_max_cell"], 4),
        "| verdicts", s["verdict"], "| t recompute mismatches", s["t_recompute_mismatches"])
    tot = s["pooled"]["none"]["t_reject"] + s["pooled"]["tail"]["t_reject"]
    say("T2 share of false rejections on no-draw panels", round(s["pooled"]["none"]["t_reject"] / tot, 4), "of", tot,
        "; no-draw share of panels", round(s["pooled"]["none"]["n_panels"] / (s["pooled"]["none"]["n_panels"] + s["pooled"]["tail"]["n_panels"]), 4))
    byC = {}
    for r in rows:
        b = byC.setdefault(r["C"], [0, 0, 0, 0])
        b[0] += r["none"]["t_reject"]; b[1] += r["none"]["n_verdict"]; b[2] += r["tail"]["t_reject"]; b[3] += r["tail"]["n_verdict"]
    say("T2 by C (no-draw rate, tail rate):", {C: (round(b[0] / b[1], 3) if b[1] else None, round(b[2] / b[3], 3)) for C, b in sorted(byC.items())})


NAMES = [("note_t", r"$t$ on the Kish count (as in Section~\ref{sec:fail})"), ("cr1_g1", r"CR1, $G-1$ df"),
         ("cr2_bm", "CR2, Bell--McCaffrey df"), ("pct_t", "percentile-$t$ cluster bootstrap"),
         ("wild_mammen", "wild bootstrap-$t$, Mammen"), ("wild_webb", "wild bootstrap-$t$, Webb"),
         ("johnson", r"Johnson's skewness-adjusted $t$")]


def t3():
    d = json.loads((A4 / "t3.json").read_text())
    fc = set(json.loads((RES / "failing_cells.json").read_text())["primary_0.10"])
    rows = d["cells"]
    F = [r for r in rows if r["cell_id"] in fc]
    mid = [r for r in F if r["skew_label"] in ("4", "6", "8", "11.16")]
    top = [r for r in F if r["skew_label"] == "414.36"]
    ctrl = [r for r in rows if r["block"] == "main" and r["skew_label"] == "0" and r["C"] >= 8]
    lines = []
    for k, name in NAMES:
        g = [r[f"{k}_null"] for r in ctrl if r[f"{k}_null"] is not None]
        nm = np.mean([r[f"{k}_null"] for r in mid if r[f"{k}_null"] is not None])
        nt = np.mean([r[f"{k}_null"] for r in top if r[f"{k}_null"] is not None])
        pw = np.mean([(r[f"{k}_plus"] + r[f"{k}_minus"]) / 2 for r in F if r[f"{k}_plus"] is not None])
        if k == "note_t":
            rep_m = rep_t = "--"
        else:
            ok = lambda r: r[f"{k}_null"] <= 0.10 and (r[f"{k}_plus"] + r[f"{k}_minus"]) / 2 >= 0.50  # noqa: E731
            rep_m, rep_t = f"{sum(ok(r) for r in mid)}", f"{sum(ok(r) for r in top)}"
        lines.append(f"{name} & {min(g):.3f}--{max(g):.3f} & {nm:.3f} & {nt:.3f} & {pw:.2f} & {rep_m} & {rep_t}\\\\")
        say(f"T3 {k}: gauss C>=8 {min(g):.3f}-{max(g):.3f} mean {np.mean(g):.3f}; null mean 4-11 {nm:.3f}; 414 {nt:.3f}; power {pw:.3f}; repairs {rep_m}/{len(mid)} {rep_t}/{len(top)}")
    (TAB / "tab_repair.tex").write_text("\n".join(lines) + "\n")
    say("T3 verdict", d["verdict"])
    # Johnson by C and skew in failing cells
    for sk in ("4", "11.16", "414.36"):
        say(f"T3 johnson null by C at skew {sk}:",
            {C: round(float(np.mean([r['johnson_null'] for r in F if r['C'] == C and r['skew_label'] == sk])), 3)
             for C in sorted({r['C'] for r in F if r['skew_label'] == sk})})
    rp = [r for r in F if r["skew_label"] == "414.36"]
    say("T3 johnson repaired 414 cells:", [(r["cell_id"], r["C"], r["rho"], r["weight_skew"], round(r["johnson_null"], 3)) for r in rp
                                          if r["johnson_null"] <= 0.10 and (r["johnson_plus"] + r["johnson_minus"]) / 2 >= 0.5])
    # Johnson's directional power
    say("T3 johnson power plus/minus mean:", round(np.mean([r["johnson_plus"] for r in F]), 3), round(np.mean([r["johnson_minus"] for r in F]), 3),
        "| note_t:", round(np.mean([r["note_t_plus"] for r in F]), 3), round(np.mean([r["note_t_minus"] for r in F]), 3))
    allmain = [r for r in rows if r["block"] == "main" and r["C"] >= 8]
    for sk in ("0.5", "1", "2", "4"):
        v = [r["johnson_null"] for r in allmain if r["skew_label"] == sk]
        say(f"T3 johnson main grid null at skew {sk}: {min(v):.3f}-{max(v):.3f}")


def t5():
    d = json.loads((A4 / "t5.json").read_text())
    rows = d["cells"]
    lines = []
    for pi in (0.5, 0.2):
        lines.append(r"\multicolumn{6}{l}{\emph{treated share " + f"{pi:g}" + r"}}\\")
        for C in (8, 20, 50):
            for sk in ("0", "4", "414.36"):
                r = next(x for x in rows if x["C"] == C and x["skew_label"] == sk and x["pi"] == pi and x["rho"] == 94.0)
                q = next(x for x in rows if x["C"] == C and x["skew_label"] == sk and x["pi"] == pi and x["rho"] == 16.0)
                nt = "--" if r["note_t"] is None else f"{r['note_t']:.3f}"
                lines.append(f"\\quad $C={C}$, skewness {sk} & {nt} & {r['cr1_g1']:.3f} & {r['cr2_bm']:.3f} & {r['wild_rademacher']:.3f} & {q['cr1_g1']:.3f}\\\\")
    (TAB / "tab_slope.tex").write_text("\n".join(lines) + "\n")
    say("T5 verdict", d["verdict"])
    b = [next(x for x in rows if x["C"] == C and x["skew_label"] == "414.36" and x["pi"] == 0.2 and x["rho"] == rho)["cr1_g1"]
         - next(x for x in rows if x["C"] == C and x["skew_label"] == "0" and x["pi"] == 0.2 and x["rho"] == rho)["cr1_g1"]
         for C in (8, 20, 50) for rho in (16.0, 94.0)]
    say("T5 (b) differences 414 minus 0 at pi 0.2:", [round(x, 3) for x in b])
    a = max(x["cr1_g1"] for x in rows if x["pi"] == 0.5 and x["skew_label"] != "0")
    say("T5 (a) max CR1 at pi 0.5 skew>=4:", round(a, 3))
    g = [x["cr1_g1"] for x in rows if x["skew_label"] == "0" and x["pi"] == 0.2]
    say("T5 gauss pi 0.2 CR1 range:", round(min(g), 3), round(max(g), 3))
    w = [x["wild_rademacher"] for x in rows]
    say("T5 wild range:", round(min(w), 3), round(max(w), 3))


def anchor():
    d = json.loads((RES / "anchor.json").read_text())
    lines = []
    for v in ("bybit_perp", "binance_um", "hyperliquid", "fills"):
        a = d[v]
        lines.append(f"{a['venue']} & {a['coins']} & {a['kish_coins']:.1f} & {a['rho']:.1f} & {a['sample_skewness']:+.2f} & "
                     f"{a['skewness_cap_at_C']:.2f} & {a['lognormal_sigma']:.2f} & {a['implied_skewness']:+.1f}\\\\")
        say("anchor", json.dumps(a))
    r = returns_row()
    lines.append(f"Daily returns, 50 coins & {r['clusters']} & {r['kish']:.1f} & {r['rho']:.2f} & {r['realised_skewness']:+.2f} & "
                 f"{r['cap']:.2f} & -- & --\\\\")
    say("anchor returns", json.dumps(r))
    (TAB / "tab_anchor.tex").write_text("\n".join(lines) + "\n")


def returns_row():
    import amendment6 as a6
    _, m, W, within = a6.load_returns()
    r = json.loads((RES / "amendment6" / "r1.json").read_text())["returns"]["panel"]
    C = len(m)
    r.update(kish=float(core.effective_clusters(W)), cap=(C - 2) * (C - 1) / C ** 1.5)
    return r


def failing_marked():
    """Table 2 with the real panels marked at the nearest rho row (by log distance), skewness from S1."""
    cells = json.loads((RES / "cells.json").read_text())["cells"]
    ids = set(json.loads((RES / "failing_cells.json").read_text())["primary_0.10"])
    an = json.loads((RES / "anchor.json").read_text())
    marks = {}
    import amendment5 as a5
    import amendment6 as a6
    sys.path.insert(0, str(ROOT / "note"))
    from make_a5_assets import heavy_miss
    from scipy.stats import norm
    _, FM, FW = a5.load_real()
    _, RM, RW, _ = a6.load_returns()
    miss8 = {"fills": heavy_miss(FM, FW, 8)[1], "returns": heavy_miss(RM, RW, 8)[1]}
    say("anchor miss8", miss8)
    rr = returns_row()
    an["returns"] = dict(rho=rr["rho"], sample_skewness=rr["realised_skewness"])
    for v, sym in (("bybit_perp", "a"), ("binance_um", "b"), ("hyperliquid", "c"), ("fills", "d"), ("returns", "e")):
        rho = an[v]["rho"]
        row = min(core.RHOS, key=lambda r: abs(math.log(r / rho)))
        if v in ("fills", "returns"):
            # whole populations: the lognormal skewness with the same chance that 8 clusters miss the half-total set
            col = min([(lab, sg) for lab, _, sg in core.SKEWS[1:]], key=lambda x: abs(norm.cdf(x[1]) ** 8 - miss8[v]))[0]
        else:  # |sample skewness|, a lower bound for the markouts
            sk = abs(an[v]["sample_skewness"])
            col = min([lab for lab, _, _ in core.SKEWS[:5]], key=lambda lab: abs(float(lab) - sk))
        marks.setdefault((row, col), []).append(sym)
    main = [c for c in cells if c["block"] == "main"]
    skews = [lab for lab, _, _ in core.SKEWS]
    lines = []
    for rho in core.RHOS:
        row = []
        for s in skews:
            n = sum(1 for c in main if c["rho"] == rho and c["skew_label"] == s and c["cell_id"] in ids)
            m = None  # real panels are marked on the heatmap (note/make_figs.py), not in this table
            row.append(f"{n}" + (r"$^{\mathrm{" + ",".join(m) + "}}$" if m else ""))
        tot = sum(1 for c in main if c["rho"] == rho and c["cell_id"] in ids)
        lines.append(f"{rho:g} & " + " & ".join(row) + f" & {tot}\\\\")
    (TAB / "tab_failing.tex").write_text("\n".join(lines) + "\n")
    say("anchor marks", marks)


def precision():
    s = json.loads((RES / "precision" / "summary.json").read_text())
    J = ["percentile", "t", "two_way", "wild"]
    fc = set(json.loads((RES / "failing_cells.json").read_text())["primary_0.10"])
    new = {r["cell_id"] for r in s["cells"] if all(r[f"{e}_verdict_rate"] >= 0.5 and r[f"{e}_rate"] is not None and r[f"{e}_rate"] > 0.10 for e in J)}
    ext = [r for r in s["cells"] if r["reps"] > r["reps_stored"]]
    reps_new = sum(r["reps"] - r["reps_stored"] for r in ext)
    say("precision: extended", len(ext), "cells,", reps_new, "new replications; fence mismatches", s["fence_mismatches"])
    say("precision: failing at the longer runs", len(new), "lost", sorted(fc - new), "gained", sorted(new - fc))
    d = [r["percentile999_rate"] - r["percentile_rate"] for r in s["cells"] if r["percentile_rate"] is not None]
    say(f"precision: percentile 999 minus 400, mean {np.mean(d):+.4f}, max abs {np.max(np.abs(d)):.4f}")
    dd = [abs(r["t_rate"] - r["t_rate_first_" + str(r["reps_stored"])]) for r in ext if r["t_rate"] is not None]
    say(f"precision: |t rate at 2,400 minus at 600| over extended cells, mean {np.mean(dd):.4f}, max {np.max(dd):.4f}")
    cells = {c["cell_id"]: c for c in json.loads((RES / "cells.json").read_text())["cells"]}
    for cid in sorted((fc - new) | (new - fc)):
        r = next(x for x in s["cells"] if x["cell_id"] == cid)
        c = cells[cid]
        say("  swap", cid, c["block"], "C", c["C"], "skew", c["skew_label"], "rho", c["rho"], "ws", c["weight_skew"],
            {e: round(r[f"{e}_rate"], 3) for e in J}, "reps", r["reps"])
    tot = sum(c["reps_run"] for c in cells.values()) + reps_new
    say("precision: total replications including the extension", tot)


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    s1_split(); t2(); t3(); t5(); anchor(); failing_marked(); precision()
    (TAB / "a4_numbers.txt").write_text("\n".join(OUT) + "\n")
    print("\n".join(OUT))


if __name__ == "__main__":
    main()
