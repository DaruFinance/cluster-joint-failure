"""Anchor the size map to real panels (descriptive, after Amendment 4).

    python src/anchor.py

Panels: the per-coin, per-day entry-markout panels of the crypto-adverse-selection repository
(reproduce/panels/{bybit_perp,binance_um,hyperliquid}_coindays.csv at the pinned commit), value =
net_markout_bp_10s, weight = n_fills, cluster = coin. For each venue:
- cluster means m_c (fill-weighted) and row noise: the fill-weighted within-coin SD of the rows;
- cluster-effect SD by the method of moments: var(m_c) minus the mean sampling variance of m_c;
- rho on the sweep's scale: rho = sqrt(12) * effect SD / noise SD (the sweep's cluster mean has 12 rows
  of unit noise);
- sample skewness of m_c with the S1 formula, which is capped at (C-2)(C-1)/C^1.5, so it is a lower bound
  for a long-tailed population;
- a three-parameter lognormal fitted to m_c by maximum likelihood (mirrored when the skew is negative),
  its sigma and implied skewness, with a 95% percentile interval from 2,000 coin resamples.
The sampling noise in m_c is ignored by the lognormal fit; it is small next to the effect SD here.
Writes results/anchor.json.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PANELS = core.REPO / "reproduce" / "panels"
VENUES = {"bybit_perp": "Bybit perpetuals", "binance_um": "Binance USD-M", "hyperliquid": "Hyperliquid"}


def load(v):
    rows = {}
    with open(PANELS / f"{v}_coindays.csv") as f:
        for r in csv.DictReader(f):
            x, w = r["net_markout_bp_10s"], r["n_fills"]
            if x in ("", "nan") or w in ("", "nan") or float(w) <= 0 or not math.isfinite(float(x)):
                continue
            rows.setdefault(r["coin"], []).append((float(x), float(w)))
    return {c: np.array(v) for c, v in rows.items() if len(v) >= 2}


def lognormal_sigma(m, sign):
    x = sign * m
    shape, loc, scale = stats.lognorm.fit(x, loc=min(x) - 1e-6 * (np.ptp(x) + 1))
    return float(shape)


def main():
    out = {}
    rng = np.random.default_rng(20261204)
    for v, name in VENUES.items():
        d = load(v)
        C = len(d)
        m = np.array([(a[:, 0] * a[:, 1]).sum() / a[:, 1].sum() for a in d.values()])
        W = np.array([a[:, 1].sum() for a in d.values()])
        n = np.array([len(a) for a in d.values()])
        # within-coin noise, fill-weighted, pooled
        within = np.array([np.average((a[:, 0] - mm) ** 2, weights=a[:, 1]) * len(a) / (len(a) - 1)
                           for a, mm in zip(d.values(), m)])
        noise_sd = float(np.sqrt(np.average(within, weights=n - 1)))
        kish_n = np.array([a[:, 1].sum() ** 2 / (a[:, 1] ** 2).sum() for a in d.values()])
        samp_var = within / kish_n
        eff_var = float(m.var(ddof=1) - samp_var.mean())
        eff_sd = math.sqrt(max(eff_var, 0.0))
        rho = math.sqrt(12) * eff_sd / noise_sd
        skew, s1, *_ = core.shape_stats(m, W)
        sign = 1.0 if skew >= 0 else -1.0
        sig = lognormal_sigma(m, sign)
        boots = []
        for _ in range(2000):
            mb = m[rng.integers(0, C, C)]
            if np.ptp(mb) == 0:
                continue
            try:
                boots.append(lognormal_sigma(mb, sign))
            except Exception:  # noqa: BLE001
                pass
        lo, hi = np.percentile(boots, [2.5, 97.5])
        out[v] = dict(venue=name, coins=C, coin_days=int(n.sum()), kish_coins=float(core.effective_clusters(W)),
                      noise_sd_bp=noise_sd, effect_sd_bp=eff_sd, rho=rho, sample_skewness=skew,
                      skewness_cap_at_C=(C - 2) * (C - 1) / C ** 1.5,
                      lognormal_sigma=sig, lognormal_sigma_ci95=[float(lo), float(hi)],
                      implied_skewness=core.lognormal_skewness(sig) * sign,
                      implied_skewness_ci95=[core.lognormal_skewness(float(lo)) * sign,
                                             core.lognormal_skewness(float(hi)) * sign],
                      tail_direction="positive" if sign > 0 else "negative")
        print(json.dumps(out[v]))
    (ROOT / "results" / "anchor.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
