#!/usr/bin/env python3
"""Build a low-rank Sigma_c correction file from a residual set.

Replaces the original build_correction.py, which was lost; this version was reconstructed
from the output schema and VERIFIED against the surviving cor_r29_full_realpt.npz --
mu_r exact, U subspace overlap 1.000000, a to rel err 0.0000, w to 1e-4.

WHAT THE FILE MEANS
    noisy_obs draws   eps ~ N(mu_r, Sigma_c / w),   Sigma_c = I + U diag(a) U^T
    and applies Sigma_c^{1/2} eps = eps + U (sqrt(1+a) - 1) U^T eps.
    mu_r is NOT scaled by w^{-1/2}: it is a fixed displacement, so the quadratic form the
    likelihood tempers stays fixed and the w-amortisation remains exact.

HOW IT IS FITTED
    Sigma_c = w * Cov(r), written as I + low rank. w is set so the BULK (non-top-k)
    eigenvalues of w*Cov(r) sit at 1, leaving the top-k at 1 + a_i:
        mu_r = mean(r)
        U    = top-k eigenvectors of Cov(r - mu_r)
        w    = 1 / mean(lam[k:])
        a    = w * lam[:k] - 1
    w_trace = d_eff / trace(Cov) is carried for schema parity only; nothing reads it.

RESIDUAL SOURCES -- the deployability tier (see experiments.md "Framing: two tiers")
    paired  r = phi(x_hifi) - phi(f_lofi(theta_true))   ORACLE. Needs theta, so no real
            patient can supply it. Legitimate as a ceiling, not as a deployed model.
    nn      r = phi(x) - phi(bank[argmin])              deployable but badly biased: the
            hard NN slides theta along the lofi manifold to absorb misspecification, so it
            underestimates the T-perp residual ~3x and recovers only 0.596 of the paired
            subspace at rank 29 (chance 0.360).
    ot      r = phi(x) - (entropic-OT barycentric projection onto the lofi sample)
            deployable and much better: matches the two DISTRIBUTIONS rather than
            minimising each case's distance, so no case is over-fitted to its closest bank
            member. Recovers 0.780 of the paired subspace at rank 29.

    OT recovers ~57% of the paired residual ENERGY, so its self-consistent w comes out
    higher (3.32 vs 2.50 at rank 29 on v2realcal). That is internally consistent, but it
    means an OT arm carries somewhat weaker noise than a paired arm at the same nominal w.
    The MEAN transfers nearly exactly either way: ||mu_r||^2 8.617 (OT) vs 8.718 (paired).

The rank must match the metric's dimension: 29 for d_eff 156 (v2realcal), 32 for d_eff
180 (the real-patient metric). A correction cannot be loaded against a different d_eff.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def sinkhorn_bary(src, dst, device, blur=None, iters=120):
    """Barycentric projection of src onto dst under an entropic OT coupling.

    Returns, per src row, the coupling-weighted mean of dst -- a distribution-matched
    counterpart rather than the single closest point, which is the whole reason to prefer
    it to the nearest neighbour here. Inlined rather than imported: results/*/scripts is
    neither git-tracked nor part of this repo, and depending on it is how the previous
    builder became unreproducible.
    """
    import torch
    S = torch.from_numpy(src).to(device).double()
    D = torch.from_numpy(dst).to(device).double()
    C = torch.cdist(S, D) ** 2
    if blur is None:
        blur = 0.05 * C.median()
    K = torch.exp(-C / blur)
    n, m = len(S), len(D)
    a = torch.full((n,), 1.0 / n, device=device, dtype=torch.float64)
    b = torch.full((m,), 1.0 / m, device=device, dtype=torch.float64)
    v = torch.ones(m, device=device, dtype=torch.float64) / m
    for _ in range(iters):
        u = a / (K @ v + 1e-300)
        v = b / (K.T @ u + 1e-300)
    P = u[:, None] * K * v[None, :]
    P = P / (P.sum(1, keepdim=True) + 1e-300)
    return (P @ D).cpu().numpy()


def fit(r, k, d_eff, level):
    """Sigma_c = w*Cov(r) as I + U diag(a) U^T, with w pinning the bulk eigenvalues to 1."""
    mu = r.mean(0)
    C = np.cov((r - mu).T)
    lam, V = np.linalg.eigh(C)
    lam, V = lam[::-1], V[:, ::-1]
    if k >= len(lam):
        raise SystemExit(f"rank {k} leaves no bulk eigenvalues to normalise against "
                         f"(dimension {len(lam)})")
    w = 1.0 / lam[k:].mean()
    return dict(mu_r=mu.astype(np.float32), U=V[:, :k].astype(np.float32),
                a=(w * lam[:k] - 1.0).astype(np.float32), w=np.float64(w),
                w_trace=np.float64(d_eff / np.trace(C)), rank=np.int64(k),
                d_eff=np.int64(d_eff), projected=np.bool_(False), level=np.str_(level))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True,
                    help="nn_vs_paired_<level>.npz from sigma_c_nn_identifiability.py; "
                         "supplies r_paired, r_nn and the manifest positions")
    ap.add_argument("--source", required=True, choices=("paired", "nn", "ot"))
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--ckpt-dir", required=True, help="supplies the frozen metric")
    ap.add_argument("--level", default="hifi_v2_test")
    ap.add_argument("--data-root", default=None,
                    help="nested-sim data root, needed only for --source ot")
    ap.add_argument("--stats-path", default=None, help="needed only for --source ot")
    ap.add_argument("--ot-n", type=int, default=8000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    d = np.load(a.npz)
    meta = json.load(open(Path(a.ckpt_dir) / "gibbs_metric.json"))
    d_eff = int(meta["d_eff"])

    if a.source in ("paired", "nn"):
        r = d[f"r_{a.source}"].astype(np.float64)
    else:
        import torch
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from dataset import ReducedCVDataset, load_manifest, load_stats
        from train_gibbs_npe import Metric, Observables, phi_from_z
        if not (a.data_root and a.stats_path):
            raise SystemExit("--source ot needs --data-root and --stats-path")
        stats = load_stats(a.stats_path)
        obs = Observables(stats)
        metric = Metric.from_npz(Path(a.ckpt_dir) / "gibbs_metric.npz", meta["ell"])
        pos = d["pos"]

        def phi_of(set_name):
            man = load_manifest(Path(a.data_root) / set_name / "manifest.json")
            ds = ReducedCVDataset(str(Path(a.data_root) / set_name),
                                  [man["index"][i] for i in pos], stats)
            x = np.stack([ds[i][1].numpy() for i in range(len(ds))])
            ds.close()
            return phi_from_z(x, obs, metric).astype(np.float64)

        phi_hi, phi_lo = phi_of(a.level), phi_of("lofi_test")
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        rng = np.random.RandomState(3)
        n = min(a.ot_n, len(phi_hi), len(phi_lo))
        s1 = rng.choice(len(phi_hi), n, replace=False)
        s2 = rng.choice(len(phi_lo), n, replace=False)
        print(f"OT: {n} vs {n} on {dev} ...", flush=True)
        r = phi_hi[s1] - sinkhorn_bary(phi_hi[s1], phi_lo[s2], dev)

    print(f"source {a.source}  r {r.shape}  E = {np.square(r).sum(1).mean():.4f}")
    c = fit(r, a.rank, d_eff, a.level)
    np.savez(a.out, **c)
    print(f"wrote {a.out}")
    print(f"  rank {a.rank}  d_eff {d_eff}  w {float(c['w']):.6f}  "
          f"||mu_r||^2 {float((c['mu_r'] ** 2).sum()):.4f}  "
          f"a in [{float(c['a'].min()):.3g}, {float(c['a'].max()):.3g}]")


if __name__ == "__main__":
    main()
