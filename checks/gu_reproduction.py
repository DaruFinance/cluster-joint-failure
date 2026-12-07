"""Check that our Gafarov-Ura analytic critical value (src/amendment8.py gu_reject) reproduces their Design 2.

    python checks/gu_reproduction.py

Design 2 of Gafarov and Ura (arXiv:2603.24786): N_g = 1, X = 1, Y = demeaned unit exponential, test of mean 0.
Their Appendix B Tables 3 and 4 report the analytic method's rejection rate and median critical value at
G = 10, 25, 50, 75, 100, 200. We draw 100,000 samples per G (seed 20261207) and report both next to theirs.
Writes checks/gu_reproduction.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import amendment8 as a8  # noqa: E402

PAPER = {10: (0.089, 2.479), 25: (0.066, 2.234), 50: (0.055, 2.121), 75: (0.056, 2.076), 100: (0.054, 2.050), 200: (0.050, 2.008)}

rng = np.random.default_rng(20261207)
out = {}
for G, (rp, cvp) in PAPER.items():
    m = rng.exponential(1.0, (100000, G)) - 1.0
    rj, cv = a8.gu_reject(m, np.ones_like(m))
    out[str(G)] = dict(reject_ours=float(rj.mean()), reject_paper=rp, paper_mc_se=float(np.sqrt(rp * (1 - rp) / 10000)),
                       cv_median_ours=float(np.median(cv)), cv_median_paper=cvp)
    print(G, json.dumps(out[str(G)]))
(ROOT / "checks" / "gu_reproduction.json").write_text(json.dumps(out, indent=1))
