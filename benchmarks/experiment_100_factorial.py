"""100-cell factorial study of holographic retrieval vs load and quantization.

Factors: d in {128,256,512,1024,2048}, d/K in {8,16,32,48,64},
quantizer in {float64,8,4,2} bits. Each cell has five independently seeded
trials, a 128-item unitary symbol codebook, and no learned parameters.
Run: PYTHONPATH=src python benchmarks/experiment_100_factorial.py
"""
import itertools
import json
import sys

import numpy as np

sys.path.insert(0, "src")
from holoneuralese.unitary_hrr import bind, deterministic_role_vector, sample_unitary_codebook, unbind

SEED = 20261231
DIMS = (128, 256, 512, 1024, 2048)
LOADS = (8, 16, 32, 48, 64)
BITS = (None, 8, 4, 2)
N = 512
REPEATS = 5


def quantize(x, bits):
    if bits is None:
        return x
    qmax = 2**(bits-1)-1
    scale = max(float(np.max(np.abs(x))) / qmax, 1e-15)
    return np.clip(np.rint(x/scale), -qmax-1, qmax) * scale


def run_cell(d, load, bits, cell):
    rng = np.random.default_rng(SEED + cell * 1009)
    K = max(1, round(d/load))
    acc, cosine = [], []
    for trial in range(REPEATS):
        trial_rng = np.random.default_rng(SEED + cell*1009 + trial*9176)
        _, cb = sample_unitary_codebook([f"sym-{i}" for i in range(N)], d,
                                        int(trial_rng.integers(2**31)))
        chosen = trial_rng.choice(N, K, replace=False)
        roles = [deterministic_role_vector(f"factorial-role-{j}", d, SEED) for j in range(K)]
        psi = sum((bind(roles[j], cb[idx]) for j, idx in enumerate(chosen)), np.zeros(d))
        psi = quantize(psi, bits)
        hits, cos = 0, []
        for j, idx in enumerate(chosen):
            decoded = unbind(roles[j], psi)
            sims = cb @ decoded
            hits += int(np.argmax(sims) == idx)
            cos.append(float(sims[idx] / (np.linalg.norm(decoded) + 1e-15)))
        acc.append(hits/K); cosine.append(float(np.mean(cos)))
    a, c = np.asarray(acc), np.asarray(cosine)
    sd = float(a.std(ddof=1)) if REPEATS > 1 else 0
    return {"experiment": cell+1, "d": d, "K": K, "d_over_K": d/K,
            "bits": bits or "float64", "codebook_size": N, "repeats": REPEATS,
            "top1_mean": float(a.mean()), "top1_sd": sd,
            "top1_ci95_normal": [float(max(0,a.mean()-1.96*sd/np.sqrt(REPEATS))),
                                  float(min(1,a.mean()+1.96*sd/np.sqrt(REPEATS)))],
            "cosine_mean": float(c.mean()), "per_trial_top1": a.tolist()}


def main():
    cells = list(itertools.product(DIMS, LOADS, BITS))
    assert len(cells) == 100
    results = []
    for i, (d, load, bits) in enumerate(cells):
        row = run_cell(d, load, bits, i)
        results.append(row)
        print(json.dumps(row), flush=True)
    print("SUMMARY " + json.dumps({"seed": SEED, "factorial_cells": len(results),
                                  "results": results}), flush=True)


if __name__ == "__main__":
    main()
