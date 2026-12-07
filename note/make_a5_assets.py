"""Tables and numbers for the Amendment 5 material and the Section 5 proposition, from committed results only.

    python note/make_a5_assets.py

Reads results/amendment5/{x1,x2,x3}.json, results/amendment4/{t2,t3,t5}.json, results/amendment7/j1.json, results/amendment8/k.json.
Writes note/tables/tab_{bars,slope_split,real,prop}.tex and note/tables/a5_numbers.txt.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import nct, norm
from scipy.stats import t as tdist

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
TAB = ROOT / "note" / "tables"
OUT = []
SIG = {"4": 0.832555, "11.16": 1.2, "414.36": 2.0}


def say(*a):
    OUT.append(" ".join(str(x) for x in a))


def bars():
    """One table for every alternative: the pre-specified repair count and the stricter power bars."""
    x = json.loads((RES / "amendment5" / "x1.json").read_text())
    t3 = json.loads((RES / "amendment4" / "t3.json").read_text())["cells"]
    fc = set(json.loads((RES / "failing_cells.json").read_text())["primary_0.10"])
    F = [r for r in t3 if r["cell_id"] in fc]
    ctrl = [r for r in t3 if r["block"] == "main" and r["skew_label"] == "0" and r["C"] >= 8]
    mid = [r for r in F if r["skew_label"] != "414.36"]
    top = [r for r in F if r["skew_label"] == "414.36"]
    mean = lambda rs, k: float(np.mean([r[k] for r in rs if r[k] is not None]))  # noqa: E731
    g = [r["note_t_null"] for r in ctrl if r["note_t_null"] is not None]
    lines = [f"$t$ (Section~\\ref{{sec:fail}}) & {min(g):.3f}--{max(g):.3f} & {mean(mid, 'note_t_null'):.3f} & "
             f"{mean(top, 'note_t_null'):.3f} & {mean(F, 'note_t_plus'):.2f} & {mean(F, 'note_t_minus'):.2f} & -- & -- & -- & --\\\\"]
    names = [("cr1_g1", "CR1, $G-1$"), ("cr2_bm", "CR2, Bell--McCaffrey"), ("wild_webb", "Wild, Webb"),
             ("wild_mammen", "Wild, Mammen"), ("pct_t", "Percentile-$t$"), ("johnson", "Johnson, unweighted"),
             ("johnson_w", "Johnson, weighted$^*$"), ("johnson_w_gated", "Johnson, weighted, abstaining$^*$")]
    for k, name in names:
        t = x["repairs"][k]
        sm = x["summary"][k]
        cells = [f"{t[f'avg_0.5']['4-11.16'][0]}/{t[f'avg_0.5']['414.36'][0]}"] + \
                [f"{t[f'weak_{b}']['4-11.16'][0]}/{t[f'weak_{b}']['414.36'][0]}" for b in (0.5, 0.6, 0.7)]
        lines.append(f"{name} & {sm['gauss_min']:.3f}--{sm['gauss_max']:.3f} & {sm['null_mid']:.3f} & {sm['null_top']:.3f} & "
                     f"{sm['power_plus']:.2f} & {sm['power_minus']:.2f} & " + " & ".join(cells) + "\\\\")
        say("X1", k, json.dumps(sm), json.dumps(t))
        if k == "cr2_bm":
            j = json.loads((RES / "amendment7" / "j1.json").read_text())
            t, sm = j["repairs"], j["summary"]
            cells = [f"{t['avg_0.5']['4-11.16'][0]}/{t['avg_0.5']['414.36'][0]}"] + \
                    [f"{t[f'weak_{b}']['4-11.16'][0]}/{t[f'weak_{b}']['414.36'][0]}" for b in (0.5, 0.6, 0.7)]
            lines.append(f"CR3, jackknife$^*$ & {sm['gauss_min']:.3f}--{sm['gauss_max']:.3f} & {sm['null_mid']:.3f} & {sm['null_top']:.3f} & "
                         f"{sm['power_plus']:.2f} & {sm['power_minus']:.2f} & " + " & ".join(cells) + "\\\\")
            say("J1", json.dumps(sm), json.dumps(t))
    k8 = json.loads((RES / "amendment8" / "k.json").read_text())
    for k, name in (("gu", "Gafarov--Ura critical value$^*$"), ("csb", "Cluster score bootstrap$^{*\\dagger}$"),
                    ("wcr_v", "Wild, WCR-V (jackknife)$^*$"), ("wcu_b", "Wild, WCU-B (jackknife)$^*$")):
        t, sm = k8["repairs"][k], k8["summary"][k]
        cells = [f"{t['avg_0.5']['4-11.16'][0]}/{t['avg_0.5']['414.36'][0]}"] + \
                [f"{t[f'weak_{b}']['4-11.16'][0]}/{t[f'weak_{b}']['414.36'][0]}" for b in (0.5, 0.6, 0.7)]
        lines.append(f"{name} & {sm['gauss_min']:.3f}--{sm['gauss_max']:.3f} & {sm['null_mid']:.3f} & {sm['null_top']:.3f} & "
                     f"{sm['power_plus']:.2f} & {sm['power_minus']:.2f} & " + " & ".join(cells) + "\\\\")
        say("K8", k, json.dumps(sm), json.dumps(t))
    (TAB / "tab_repair_all.tex").write_text("\n".join(lines) + "\n")


def slope_split():
    x2 = json.loads((RES / "amendment5" / "x2.json").read_text())
    t5 = json.loads((RES / "amendment4" / "t5.json").read_text())["cells"]
    lines = []
    for r in x2:
        if r["rho"] != 94.0:
            continue
        g = next(c for c in t5 if c["C"] == r["C"] and c["pi"] == 0.2 and c["skew_label"] == "0" and c["rho"] == 94.0)
        grp = {}
        for tag, keys in (("tail", ("T_tail_C_tail", "T_tail_C_none")), ("none", ("T_none_C_tail", "T_none_C_none"))):
            sh = sum(r[k]["share"] for k in keys)
            rj = sum(r[k]["share"] * (r[k]["cr1"] or 0) for k in keys)
            se = sum(r[k]["share"] * (r[k]["mean_se"] or 0) for k in keys)
            grp[tag] = (sh, rj / sh if sh else None, se / sh if sh else None)
        f = lambda v: "--" if v is None else f"{v:.3f}"  # noqa: E731
        lines.append(f"$C={r['C']}$, skewness {r['skew_label']} & {g['cr1_g1']:.3f} & {r['cr1']:.3f} & "
                     f"{grp['tail'][0]:.2f} & {f(grp['tail'][1])} & {grp['none'][0]:.2f} & {f(grp['none'][1])} & "
                     f"{grp['tail'][2] / grp['none'][2]:.1f}\\\\")
        say("X2", r["C"], r["skew_label"], "gauss", g["cr1_g1"], "skew", round(r["cr1"], 3),
            {k: [round(v, 3) if v is not None else None for v in vv] for k, vv in grp.items()})
    (TAB / "tab_slope_split.tex").write_text("\n".join(lines) + "\n")
    # all cells, both rho: rate when treated drew a tail
    allt = [(r["C"], r["skew_label"], r["rho"], r["T_tail_C_tail"]["cr1"], r["T_tail_C_none"]["cr1"]) for r in x2]
    say("X2 treated-tail rates (TT, TN):", allt)


def heavy_miss(M, W, C):
    """Smallest set of clusters carrying half the weighted total; chance a C-subset without replacement misses it all."""
    from math import comb
    tot = M * W
    o = np.argsort(-tot)
    k = int(np.searchsorted(np.cumsum(tot[o]) / tot.sum(), 0.5)) + 1
    return k, comb(len(M) - k, C) / comb(len(M), C), (1 - k / len(M)) ** C


def real():
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    import amendment5 as a5
    import amendment6 as a6
    _, FM, FW = a5.load_real()
    _, RM, RW, _ = a6.load_returns()
    x = json.loads((RES / "amendment5" / "x3.json").read_text())
    r6 = json.loads((RES / "amendment6" / "r1.json").read_text())
    s9 = json.loads((RES / "amendment9" / "s1.json").read_text())
    lines = [r"\multicolumn{13}{l}{\emph{daily fill counts, 48 markets}}\\"]
    for C in (8, 13, 20):
        r = x[f"C{C}"]
        w = r6["fills_descriptive"][f"C{C}_with"]["note_t"]
        k, mw, mr = heavy_miss(FM, FW, C)
        say("MISS", C, "k", k, "without", round(mw, 3), "with", round(mr, 3))
        lines.append(f"\\quad $C={C}$ & {mw:.3f} & {r['note_t']:.3f} & {w:.3f} & {r['percentile']:.3f} & {r['sign_flip']:.3f} & {r['cr2_bm']:.3f} & "
                     f"{r['pct_t']:.3f} & {r['johnson_w']:.3f} & {s9['fills'][str(C)]['reject']:.3f} & {r['s1_withhold_rate']:.2f} & "
                     f"{r['t_rate_withheld']:.3f} & {r['t_rate_let_through']:.3f}\\\\")
        say("X3", C, json.dumps(r), "with replacement t", w)
    lines.append(r"\multicolumn{13}{l}{\emph{daily returns, 50 coins}}\\")
    for C in (8, 13, 20):
        r = r6["returns"][f"C{C}_without"]
        w = r6["returns"][f"C{C}_with"]["note_t"]
        k, mw, mr = heavy_miss(RM, RW, C)
        say("MISS", C, "k", k, "without", round(mw, 3), "with", round(mr, 3))
        lines.append(f"\\quad $C={C}$ & {mw:.3f} & {r['note_t']:.3f} & {w:.3f} & {r['percentile']:.3f} & {r['sign_flip']:.3f} & {r['cr2_bm']:.3f} & "
                     f"{r['pct_t']:.3f} & {r['johnson_w']:.3f} & {s9['returns'][str(C)]['reject']:.3f} & {r['s1_withhold_rate']:.2f} & "
                     f"{r['t_rate_withheld']:.3f} & {r['t_rate_let_through']:.3f}\\\\")
        say("R1", C, json.dumps(r), "with replacement", json.dumps(r6["returns"][f"C{C}_with"]))
    say("R1 panel", json.dumps(r6["returns"]["panel"]), "fills top", json.dumps({k: v for k, v in r6["fills_descriptive"].items() if not k.startswith("C")}))
    (TAB / "tab_real.tex").write_text("\n".join(lines) + "\n")


def prop():
    t2 = json.loads((RES / "amendment4" / "t2.json").read_text())["cells"]
    lines = []
    for lab in ("4", "11.16", "414.36"):
        s = SIG[lab]
        P = norm.cdf(s)
        mA = math.exp(s * s / 2) / (2 * P)
        mA2 = math.exp(2 * s * s) * norm.cdf(-s) / P
        sdA = math.sqrt(mA2 - mA ** 2)
        kappa = (mA - math.exp(s * s / 2)) / sdA
        first = True
        for C in (8, 13, 20, 50):
            pa = P ** C
            pr = nct.cdf(-tdist.ppf(0.975, C - 1), C - 1, math.sqrt(C) * kappa)
            obs = [r for r in t2 if r["skew_label"] == lab and r["C"] == C and r["rho"] == 94.0 and r["block"] == "main"]
            o = obs[0]["none"] if obs else None
            n = o["n_verdict"] if o else 0
            ob = f"{o['t_reject'] / n:.2f} ({n})" if n >= 20 else "--"
            pre = f"{lab} & {kappa:+.2f} & " if first else " & & "
            first = False
            pp = "--" if lab == "414.36" else f"{pr:.2f}"
            lines.append(f"{pre}{C} & {pa:.3f} & {pp} & {ob}\\\\")
            say("PROP", lab, C, "P(A)", round(pa, 3), "kappa", round(kappa, 3), "pred", round(pr, 3), "obs", ob)
        lines.append(r"\addlinespace")
    (TAB / "tab_prop.tex").write_text("\n".join(lines[:-1]) + "\n")


def fills_bound():
    """Proposition 1's split on the empirical fill-count distribution (descriptive)."""
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    import amendment5 as a5
    _, M, _ = a5.load_real()
    o = np.argsort(-M)
    k = int(np.searchsorted(np.cumsum(M[o]) / M.sum(), 0.5)) + 1
    rest = M[o[k:]]
    kappa = (rest.mean() - M.mean()) / rest.std()
    for C in (8, 13, 20):
        pa = (1 - k / len(M)) ** C
        pr = nct.cdf(-tdist.ppf(0.975, C - 1), C - 1, math.sqrt(C) * kappa)
        say("FILLS-PROP", "k", k, "kappa", round(kappa, 3), "C", C, "P(A) with replacement", round(pa, 3),
            "pred rej|A", round(pr, 3), "lower bound", round(pa * pr, 3))


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    bars(); slope_split(); real(); prop(); fills_bound()
    (TAB / "a5_numbers.txt").write_text("\n".join(OUT) + "\n")
    print("\n".join(OUT))


if __name__ == "__main__":
    main()
