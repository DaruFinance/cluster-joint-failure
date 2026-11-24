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

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SEED_RULE = ("panel rng = default_rng(SeedSequence([20, cell_id, rep])); "
             "boot_seed = rng.integers(2**31) seeds both cluster_bootstrap calls and wild_cluster_p")


def code_sha256():
    h = hashlib.sha256()
    for name in ("core.py", "sweep.py", "pinned_files.json"):
        h.update((ROOT / "src" / name).read_bytes())
    return h.hexdigest()


def git_head():
    return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                          text=True, check=True).stdout.strip()


def require_clean():
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "src", "decisions"],
                           capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise SystemExit(f"uncommitted changes in src/ or decisions/:\n{dirty}")


CODE_SHA = code_sha256()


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
        summ = json.loads(j.read_text())
        with np.load(z) as f:
            f.files
    except Exception:
        return False
    if summ.get("code_sha256") != CODE_SHA:
        raise SystemExit(f"cell {cid} was written by other code ({summ.get('code_sha256')}); "
                         "move results/ aside instead of mixing versions")
    return True


def _work(cell):
    try:
        return _work_inner(cell)
    except BaseException as exc:  # a SystemExit in a worker would hang the pool
        raise RuntimeError(f"cell {cell['cell_id']}: {exc!r}") from None


def _work_inner(cell):
    t0 = time.time()
    summ, arr = core.run_cell(cell)
    summ["seconds"] = round(time.time() - t0, 2)
    assert HEAD, "project_git_head unset in worker"
    summ["code_sha256"] = CODE_SHA
    summ["project_git_head"] = HEAD
    summ["repo_commit"] = core.REPO_COMMIT
    summ["seed_rule"] = SEED_RULE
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


HEAD = None


def run(cells_arg, workers):
    global HEAD
    require_clean()
    HEAD = git_head()
    lock = RES / "run.lock"
    RES.mkdir(exist_ok=True)
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit(f"{lock} exists: another run is active (or remove a stale lock)")
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    try:
        _run(cells_arg, workers)
    finally:
        os.remove(lock)


def _run(cells_arg, workers):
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
    shas = {r["code_sha256"] for r in rows}
    heads = {r["project_git_head"] for r in rows}
    if len(shas) != 1:
        raise SystemExit(f"cells written by {len(shas)} code versions")
    meta = dict(repo_commit=core.REPO_COMMIT, repo_file_sha256=core.PINS,
                code_sha256=shas.pop(), project_git_heads=sorted(heads), seed_rule=SEED_RULE,
                decisions=["decisions/amendment_2.md", "decisions/amendment_2a.md"], n_cells=len(rows))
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
    require_clean()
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
    _atomic_write(RES / "calibration_meta.json", json.dumps(dict(
        code_sha256=CODE_SHA, project_git_head=git_head(), repo_commit=core.REPO_COMMIT,
        seed_rule="default_rng(SeedSequence([10000, C, rho_index, rep])), Gaussian control, weight skew 1.0",
        columns=["skew_signed"] + core.STATS, reps_per_block=core.MAIN_REPS), indent=1).encode())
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
