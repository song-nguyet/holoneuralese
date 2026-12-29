"""Compare legacy single-role reconstruction with joint residual reconstruction.

``reconstruct_from_decoded(cap, names, cb)`` defaults to joint decoding now;
``joint=False`` reproduces the legacy independent per-role decode.  This script
measures Top-1 recovery of all K branches for both, at two loads.

Run:  PYTHONPATH=src python benchmarks/joint_reconstruct.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import (
    HolographicThoughtCapsule,
    reconstruct_from_decoded,
    sample_unitary_codebook,
)

OUT = os.path.join(os.path.dirname(__file__), "joint_reconstruct_results.jsonl")


def run_cell(dim, k, m, trials=3, seed=20261229):
    rng = np.random.default_rng(seed)
    names = [f"c{i}" for i in range(m)]
    _, cb = sample_unitary_codebook(names, dim)
    roles = [f"r{i}" for i in range(k)]
    single = joint = 0
    for _ in range(trials):
        cap = HolographicThoughtCapsule(dim=dim)
        idx = rng.choice(m, k, replace=False)
        for i in range(k):
            cap.write_branch(roles[i], cb[idx[i]], 1.0)
        _, legacy = reconstruct_from_decoded(cap, names, cb, joint=False)
        _, new = reconstruct_from_decoded(cap, names, cb, joint=True)
        single += sum(legacy[roles[i]][0] == names[idx[i]] for i in range(k))
        joint += sum(new[roles[i]][0] == names[idx[i]] for i in range(k))
    n = trials * k
    return {
        "dim": dim, "k": k, "m": m, "trials": trials,
        "legacy_single_role_top1": round(single / n, 4),
        "joint_residual_top1": round(joint / n, 4),
    }


def main():
    cells = [(1024, 32, 256), (1024, 64, 256), (4096, 128, 512)]
    with open(OUT, "w", encoding="utf-8") as fh:
        for dim, k, m in cells:
            row = run_cell(dim, k, m)
            fh.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
