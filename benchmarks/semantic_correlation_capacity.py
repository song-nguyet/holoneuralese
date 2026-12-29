"""Capacity sensitivity to correlated codebooks (seeded controlled experiment).

The Stage-4 sweep uses random unitary concepts. This experiment asks whether its
K≈d/21 operating point survives when concepts share a low-rank semantic signal.
It measures exact Top-1 retrieval after unbinding each branch; no quantization.
Run: PYTHONPATH=src python benchmarks/semantic_correlation_capacity.py
"""
import json
import sys

import numpy as np

sys.path.insert(0, "src")
from holoneuralese.unitary_hrr import bind, deterministic_role_vector, sample_unitary_codebook, unbind


SEED = 20261229
TRIALS = 20
CODEBOOK_SIZE = 256
RANK = 64
DIMS = (1024, 4096)
LOADS = (16, 32, 48)  # K = d/load
NOISE = (0.0, 0.25, 0.5, 1.0)


def normalize_rows(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def correlated_codebook(rng, dim, noise):
    """Unit vectors with a rank-64 shared component plus isotropic residual."""
    basis, _ = np.linalg.qr(rng.standard_normal((dim, RANK)))
    coeff = rng.standard_normal((CODEBOOK_SIZE, RANK)) @ basis.T
    residual = rng.standard_normal((CODEBOOK_SIZE, dim))
    return normalize_rows(coeff + noise * residual)


def one_trial(rng, dim, K, codebook):
    chosen = rng.choice(CODEBOOK_SIZE, K, replace=False)
    roles = [deterministic_role_vector(f"semantic-capacity-{j}", dim, SEED) for j in range(K)]
    capsule = sum((bind(roles[j], codebook[idx]) for j, idx in enumerate(chosen)), np.zeros(dim))
    correct = 0
    for j, target in enumerate(chosen):
        decoded = unbind(roles[j], capsule)
        correct += int(np.argmax(codebook @ decoded) == target)
    return correct / K


def main():
    rng = np.random.default_rng(SEED)
    results = []
    for dim in DIMS:
        for load in LOADS:
            K = max(1, round(dim / load))
            if K >= CODEBOOK_SIZE:
                continue
            for noise in NOISE:
                scores = []
                for _ in range(TRIALS):
                    cb = (sample_unitary_codebook([f"c{i}" for i in range(CODEBOOK_SIZE)], dim,
                                                  int(rng.integers(2**31)))[1]
                          if noise == -1 else correlated_codebook(rng, dim, noise))
                    scores.append(one_trial(rng, dim, K, cb))
                a = np.asarray(scores)
                row = {"d": dim, "K": K, "d_over_K": dim / K, "rank": RANK,
                       "noise": noise, "trials": TRIALS, "mean_top1": float(a.mean()),
                       "sd_across_trials": float(a.std(ddof=1)),
                       "ci95_normal": [float(a.mean() - 1.96*a.std(ddof=1)/np.sqrt(TRIALS)),
                                       float(a.mean() + 1.96*a.std(ddof=1)/np.sqrt(TRIALS))]}
                results.append(row)
                print(json.dumps(row), flush=True)
    print("SUMMARY " + json.dumps({"seed": SEED, "codebook_size": CODEBOOK_SIZE,
                                    "results": results}), flush=True)


if __name__ == "__main__":
    main()
