"""Decoder robustness to branch-weight skew (d=1024, M=256, unit-unitary codebook).

Branch weights change the amplitude of each bound branch.  A single-role cosine
decoder normalises the extracted vector and can be dominated by heavy branches;
the joint residual/refined decoder estimates amplitudes globally.  This script
measures per-capsule branch Top-1 for five weight regimes:

  equal        : all weights 1.0
  uniform      : U(0.5, 1.0)
  loguniform   : 10^U(-2, 0)   (two orders of magnitude)
  one_dominant : weight 10.0 on role_0, 0.2 on all others
  decay        : exp(-3*i/(K-1)) (1.0 down to ~0.05)

K in {32,64,96}, 4 seeded trials/cell, fp16 URI round-trip.
Decoders: single-role unbind, greedy joint, refine8.
Output: weight_skew_robustness_results.jsonl

Run:  PYTHONPATH=src python benchmarks/weight_skew_robustness.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import (
    HolographicThoughtCapsule,
    decode_ntp_uri,
    encode_ntp_uri,
    sample_unitary_codebook,
)

OUT = os.path.join(os.path.dirname(__file__), "weight_skew_robustness_results.jsonl")
SEED = 20270203
DIM = 1024
M = 256
TRIALS = 4
MODES = ("equal", "uniform", "loguniform", "one_dominant", "decay")


def make_weights(mode, k, rng):
    if mode == "equal":
        return np.ones(k)
    if mode == "uniform":
        return rng.uniform(0.5, 1.0, k)
    if mode == "loguniform":
        return 10.0 ** rng.uniform(-2.0, 0.0, k)
    if mode == "one_dominant":
        w = np.full(k, 0.2)
        w[0] = 10.0
        return w
    if mode == "decay":
        return np.exp(-3.0 * np.arange(k) / max(1, k - 1))
    raise ValueError(mode)


def main():
    names = [f"c{i}" for i in range(M)]
    _, cb = sample_unitary_codebook(names, DIM)
    rows = []
    for ki, k in enumerate((32, 64, 96)):
        roles = [f"r{i}" for i in range(k)]
        for mi, mode in enumerate(MODES):
            rng = np.random.default_rng(SEED + 1009 * ki + 37 * mi)
            acc = {"single": [], "greedy": [], "refine8": []}
            for _ in range(TRIALS):
                cap = HolographicThoughtCapsule(dim=DIM)
                idx = rng.choice(M, k, replace=False)
                ws = make_weights(mode, k, rng)
                for i in range(k):
                    cap.write_branch(roles[i], cb[idx[i]], float(ws[i]))
                cap, _ = decode_ntp_uri(encode_ntp_uri(cap))
                s = sum(
                    cap.decode_against_codebook(roles[i], names, cb)[0][0] == names[idx[i]]
                    for i in range(k)
                ) / k
                g = cap.decode_all_residual(roles, names, cb)
                r = cap.decode_all_residual(roles, names, cb, refine_passes=8)
                acc["single"].append(s)
                acc["greedy"].append(sum(g[roles[i]][0] == names[idx[i]] for i in range(k)) / k)
                acc["refine8"].append(sum(r[roles[i]][0] == names[idx[i]] for i in range(k)) / k)
            for dname in acc:
                a = np.asarray(acc[dname])
                row = {
                    "K": k, "weight_mode": mode, "decoder": dname, "trials": TRIALS,
                    "dim": DIM, "codebook": M,
                    "mean_top1": round(float(a.mean()), 4),
                    "sd_top1": round(float(a.std(ddof=1)), 4) if TRIALS > 1 else None,
                    "per_trial_top1": [round(float(x), 4) for x in a],
                }
                rows.append(row)
                print(json.dumps(row), flush=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
