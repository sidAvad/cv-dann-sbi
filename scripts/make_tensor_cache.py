"""Extract a manifest's (theta, x) tensors once, in parallel, for --preload-cache.

train_gibbs_npe.load_sim_tensors walks the manifest one sim at a time through
ReducedCVDataset, which opens and seeks per item and measured ~200 sims/s. That is ~4 h
for a 3M set, paid again by every run that reads it. The work is CPU-bound in h5py
overhead rather than disk-bound (~10 MB/s off an NVMe), so it parallelises cleanly: one
task per batch file, the file opened once and all of its groups read together.

Order is load-bearing. train_gibbs_npe slices train as index[:n_sims] and val as
index[n_sims:n_sims+n_val_sims], so cached rows must line up with the manifest index
exactly; tasks are contiguous runs of one file and are written back at their offsets.

x is z-scored at extraction time, so the cache records which norm_stats.json produced it
and the trainer refuses a cache built with a different one.

Usage:
  python scripts/make_tensor_cache.py --sim-data-root <root> --stats-path <norm_stats.json> \
      --out <cache.pt> [--workers 64]
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dataset import (ReducedCVDataset, load_stats,  # noqa: E402
                     PARAM_KEYS_INFER, N_SCALARS)

WAVE_LEN = 4 * 201
_G = {}


def _init(root, stats_path):
    _G["root"] = root
    _G["stats"] = load_stats(stats_path)


def _work(task):
    lo, entries = task
    ds = ReducedCVDataset(_G["root"], entries, _G["stats"])
    n = len(entries)
    th = np.empty((n, len(PARAM_KEYS_INFER)), dtype=np.float32)
    x = np.empty((n, WAVE_LEN + N_SCALARS), dtype=np.float32)
    for i in range(n):
        t, xx = ds[i]
        th[i] = t.numpy()
        x[i] = xx.numpy()
    ds.close()
    return lo, th, x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-data-root", required=True)
    ap.add_argument("--stats-path", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=64)
    a = ap.parse_args()

    root = str(Path(a.sim_data_root) / "train")
    manifest = json.load(open(Path(a.sim_data_root) / "manifest_train.json"))
    idx = manifest["index"]
    n = len(idx)

    tasks, start = [], 0
    for i in range(1, n + 1):
        if i == n or idx[i]["file"] != idx[start]["file"]:
            tasks.append((start, idx[start:i]))
            start = i
    print(f"{n} sims in {len(tasks)} tasks", flush=True)

    theta = torch.empty(n, len(PARAM_KEYS_INFER), dtype=torch.float32)
    X = torch.empty(n, WAVE_LEN + N_SCALARS, dtype=torch.float32)
    t0, done = time.time(), 0
    with Pool(a.workers, initializer=_init, initargs=(root, a.stats_path)) as p:
        for lo, th, x in p.imap_unordered(_work, tasks, chunksize=1):
            theta[lo:lo + len(th)] = torch.from_numpy(th)
            X[lo:lo + len(x)] = torch.from_numpy(x)
            done += len(th)
            if done % 500_000 < 1100:
                el = time.time() - t0
                print(f"  {done}/{n}  {done/el:.0f} sims/s", flush=True)
    el = time.time() - t0
    print(f"extracted {n} sims in {el/60:.1f} min ({n/el:.0f} sims/s)", flush=True)

    torch.save({"theta": theta, "x": X, "n_sims": n,
                "manifest": str(Path(a.sim_data_root) / "manifest_train.json"),
                "stats_path": a.stats_path}, a.out)
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
