"""Sweep driver (decisions/amendment_2.md).

    python src/sweep.py grid                      # write results/grid.json
    python src/sweep.py run   --workers 12        # every cell, resumable
    python src/sweep.py run   --cells 3,17        # chosen cells only
    python src/sweep.py gather                    # results/cells.{json,csv}
    python src/sweep.py calibrate --workers 12    # B9 calibration block

Each cell writes results/cells/cell_<id>.json and results/reps/cell_<id>.npz
atomically; a rerun skips cells whose two files exist and parse.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def _atomic_write(path: Path, data: bytes):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def write_grid():
    RES.mkdir(exist_ok=True)
    grid = core.build_grid()
    path = RES / "grid.json"
    data = json.dumps(grid, indent=1).encode()
    if path.exists() and path.read_bytes() != data:
        raise SystemExit("results/grid.json exists and differs; refusing to overwrite")
    _atomic_write(path, data)
    print(f"{len(grid)} cells -> {path}")


def load_grid():
    grid = json.loads((RES / "grid.json").read_text())
    if grid != json.loads(json.dumps(core.build_grid())):
        raise SystemExit("results/grid.json does not match core.build_grid()")
    return grid


def _done(cid):
    j, z = RES / "cells" / f"cell_{cid}.json", RES / "reps" / f"cell_{cid}.npz"
    if not (j.exists() and z.exists()):
        return False
    try:
        json.loads(j.read_text())
        np.load(z).files
        return True
    except Exception:
        return False


def _work(cell):
    t0 = time.time()
    summ, arr = core.run_cell(cell)
    summ["seconds"] = round(time.time() - t0, 2)
    cid = cell["cell_id"]
    zpath = RES / "reps" / f"cell_{cid}.npz"
    tmp = zpath.with_name(zpath.name + ".tmp.npz")
    np.savez_compressed(tmp, **arr)
    os.replace(tmp, zpath)
    _atomic_write(RES / "cells" / f"cell_{cid}.json", json.dumps(summ, indent=1).encode())
    return cid, summ["seconds"]


def _cost(c):
    per_rep = {5: 0.02, 8: 0.02, 11: 0.03, 13: 0.04, 20: 0.25, 30: 0.05, 50: 0.08}[c["C"]]
    return per_rep * c["reps"]


def run(cells_arg, workers):
    (RES / "cells").mkdir(parents=True, exist_ok=True)
    (RES / "reps").mkdir(parents=True, exist_ok=True)
    grid = load_grid()
    todo = [c for c in grid if (cells_arg is None or c["cell_id"] in cells_arg) and not _done(c["cell_id"])]
    todo.sort(key=_cost, reverse=True)
    print(f"{len(todo)} cells to run with {workers} workers", flush=True)
    t0 = time.time()
    with Pool(workers, maxtasksperchild=20) as pool:
        for i, (cid, secs) in enumerate(pool.imap_unordered(_work, todo), 1):
            print(f"[{i}/{len(todo)}] cell {cid} {secs}s elapsed {time.time() - t0:.0f}s", flush=True)


def gather():
    grid = load_grid()
    missing = [c["cell_id"] for c in grid if not _done(c["cell_id"])]
    if missing:
        raise SystemExit(f"{len(missing)} cells missing, e.g. {missing[:10]}")
    rows = [json.loads((RES / "cells" / f"cell_{c['cell_id']}.json").read_text()) for c in grid]
    meta = dict(repo_commit=core.REPO_COMMIT, repo_file_sha256=core.PINS,
                decisions="decisions/amendment_2.md", n_cells=len(rows))
    _atomic_write(RES / "cells.json", json.dumps(dict(meta=meta, cells=rows), indent=1).encode())
    keys = list(rows[0].keys())
    with open(RES / "cells.csv.tmp", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)
    os.replace(RES / "cells.csv.tmp", RES / "cells.csv")
    print(f"gathered {len(rows)} cells")


def _calib_job(args):
    C, ri = args
    return C, ri, np.array([core.calibration_stats(C, ri, r) for r in range(core.MAIN_REPS)])


def calibrate(workers):
    path = RES / "calibration.npz"
    if path.exists():
        raise SystemExit("results/calibration.npz exists; refusing to overwrite")
    jobs = [(C, ri) for C in core.CS for ri in range(len(core.RHOS))]
    out = {}
    with Pool(workers) as pool:
        for C, ri, a in pool.imap_unordered(_calib_job, jobs):
            out[f"C{C}_rho{ri}"] = a  # columns: skew_signed, S1, S2, S3, S4
    tmp = path.with_name("calibration.tmp.npz")
    np.savez_compressed(tmp, **out)
    os.replace(tmp, path)
    print(f"calibration: {len(out)} blocks x {core.MAIN_REPS} panels -> {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["grid", "run", "gather", "calibrate"])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--cells", default=None)
    a = ap.parse_args()
    if a.cmd == "grid":
        write_grid()
    elif a.cmd == "run":
        run(None if a.cells is None else {int(x) for x in a.cells.split(",")}, a.workers)
    elif a.cmd == "gather":
        gather()
    else:
        calibrate(a.workers)


if __name__ == "__main__":
    main()
