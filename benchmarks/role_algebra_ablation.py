"""Controlled ablation: Fourier-unitary vs Gaussian HRR role vectors.

Same symbol codebook, dimensions, branch loads, and circular bind/unbind.
Reports self-inverse relative L2 error and branch Top-1. Seeded, no training.
Run: PYTHONPATH=src python benchmarks/role_algebra_ablation.py
"""
import json
import sys

import numpy as np

sys.path.insert(0, "src")
from holoneuralese.unitary_hrr import bind, deterministic_role_vector, sample_unitary_codebook, sample_unitary_vector, unbind

SEED = 20261231
DIMS = (256, 1024)
LOADS = (8, 16, 32)
N = 128
TRIALS = 30


def gaussian_role(rng, d):
    x = rng.standard_normal(d)
    return x / np.linalg.norm(x)


def score(rng, d, K, role_kind):
    _, cb = sample_unitary_codebook([f"symbol-{i}" for i in range(N)], d,
                                    int(rng.integers(2**31)))
    chosen = rng.choice(N, K, replace=False)
    roles = ([sample_unitary_vector(d, rng=rng) for _ in range(K)] if role_kind == "unitary"
             else [gaussian_role(rng, d) for _ in range(K)])
    psi = sum((bind(roles[j], cb[i]) for j, i in enumerate(chosen)), np.zeros(d))
    hits = 0
    for j, idx in enumerate(chosen):
        decoded = unbind(roles[j], psi)
        hits += int(np.argmax(cb @ decoded) == idx)
    r, x = roles[0], cb[chosen[0]]
    self_error = float(np.linalg.norm(unbind(r, bind(r, x)) - x) / np.linalg.norm(x))
    return hits / K, self_error


def summary(x, bounded=False):
    a = np.asarray(x)
    sd = a.std(ddof=1)
    lo, hi = a.mean()-1.96*sd/np.sqrt(len(a)), a.mean()+1.96*sd/np.sqrt(len(a))
    if bounded:
        lo, hi = max(0, lo), min(1, hi)
    return {"mean": float(a.mean()), "sd": float(sd),
            "ci95_normal": [float(lo), float(hi)]}


def main():
    rng = np.random.default_rng(SEED)
    for d in DIMS:
        for load in LOADS:
            K = max(2, round(d / load))
            if K >= N:
                continue
            for kind in ("unitary", "gaussian"):
                vals = [score(rng, d, K, kind) for _ in range(TRIALS)]
                out = {"experiment": "role_algebra_ablation", "d": d, "K": K,
                       "d_over_K": d/K, "role": kind, "trials": TRIALS,
                       "top1": summary([v[0] for v in vals], bounded=True),
                       "self_inverse_relative_l2": summary([v[1] for v in vals])}
                print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
