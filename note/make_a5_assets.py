"""Tables and numbers for the Amendment 5 material and the Section 5 proposition, from committed results only.

    python note/make_a5_assets.py

Reads results/amendment5/{x1,x2,x3}.json, results/amendment4/{t2,t3,t5}.json.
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
    x = json.loads((RES / "amendment5" / "x1.json").read_text())
    names = [("cr1_g1", "CR1, $G-1$"), ("cr2_bm", "CR2, Bell--McCaffrey"), ("wild_webb", "Wild, Webb"),
             ("wild_mammen", "Wild, Mammen"), ("pct_t", "Percentile-$t$"), ("johnson", "Johnson, unweighted"),
             ("johnson_w", "Johnson, weighted"), ("johnson_w_gated", "Johnson, weighted, abstaining")]
    lines = []
    for k, name in names:
        t = x["repairs"][k]
        cells = [f"{t[f'{d}_{b}']['4-11.16'][0]}/{t[f'{d}_{b}']['414.36'][0]}" for d in ("avg", "weak") for b in (0.5, 0.6, 0.7)]
        sm = x["summary"][k]
        lines.append(f"{name} & {sm['gauss_min']:.3f}--{sm['gauss_max']:.3f} & {sm['null_mid']:.3f} & "
                     f"{sm['power_minus']:.2f} & " + " & ".join(cells) + r"\\")
        say("X1", k, json.dumps(sm), json.dumps(t))
    (TAB / "tab_bars.tex").write_text("\n".join(lines) + "\n")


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


def real():
    x = json.loads((RES / "amendment5" / "x3.json").read_text())
    lines = []
    for C in (8, 13, 20):
        r = x[f"C{C}"]
        lines.append(f"$C={C}$ & {r['note_t']:.3f} & {r['percentile']:.3f} & {r['sign_flip']:.3f} & {r['cr2_bm']:.3f} & "
                     f"{r['pct_t']:.3f} & {r['johnson_w']:.3f} & {r['s1_withhold_rate']:.2f} & "
                     f"{r['t_rate_withheld']:.3f} & {r['t_rate_let_through']:.3f}\\\\")
        say("X3", C, json.dumps(r))
    say("X3 panel", {k: v for k, v in x.items() if not k.startswith("C")})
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
            lines.append(f"{pre}{C} & {pa:.3f} & {pr:.2f} & {ob}\\\\")
            say("PROP", lab, C, "P(A)", round(pa, 3), "kappa", round(kappa, 3), "pred", round(pr, 3), "obs", ob)
        lines.append(r"\addlinespace")
    (TAB / "tab_prop.tex").write_text("\n".join(lines[:-1]) + "\n")


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    bars(); slope_split(); real(); prop()
    (TAB / "a5_numbers.txt").write_text("\n".join(OUT) + "\n")
    print("\n".join(OUT))


if __name__ == "__main__":
    main()
