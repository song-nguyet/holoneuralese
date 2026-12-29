"""Counting-bound check across larger codebook sizes M=1024 / 4096.

Extends benchmarks/decoder_counting_bound.py (which used M=256/512) to test
whether the refined joint decoder still tracks K*log2(M) <= d when each role
chooses among 1024 or 4096 concepts.  d=1024 and d=2048, ratio ~0.875 and
~1.0, 4 trials/cell, weights U(0.5,1), fp16 URI round-trip.
Output: counting_bound_codebook_scaling_results.jsonl

Run:  PYTHONPATH=src python benchmarks/counting_bound_codebook_scaling.py
"""
import json
import math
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

OUT = os.path.join(os.path.dirname(__file__), "counting_bound_codebook_scaling_results.jsonl")
SEED = 20270204
TRIALS = 4


def run_cell(dim, m, k, trials=TRIALS):
    names = [f"c{i}" for i in range(m)]
    _, cb = sample_unitary_codebook(names, dim)
    roles = [f"r{i}" for i in range(k)]
    rng = np.random.default_rng(SEED + 1009 * dim + 37 * m + 7 * k)
    acc = {"single": [], "greedy": [], "refine8": []}
    for _ in range(trials):
        cap = HolographicThoughtCapsule(dim=dim)
        idx = rng.choice(m, k, replace=False)
        ws = rng.uniform(0.5, 1.0, k)
        for i in range(k):
            cap.write_branch(roles[i], cb[idx[i]], float(ws[i]))
        cap, _ = decode_ntp_uri(encode_ntp_uri(cap))
        acc["single"].append(sum(
            cap.decode_against_codebook(roles[i], names, cb)[0][0] == names[idx[i]]
            for i in range(k)
        ) / k)
        g = cap.decode_all_residual(roles, names, cb)
        r = cap.decode_all_residual(roles, names, cb, refine_passes=8)
        acc["greedy"].append(sum(g[roles[i]][0] == names[idx[i]] for i in range(k)) / k)
        acc["refine8"].append(sum(r[roles[i]][0] == names[idx[i]] for i in range(k)) / k)
    rows = []
    for dname in acc:
        a = np.asarray(acc[dname])
        rows.append({
            "dim": dim, "codebook": m, "k": k,
            "ratio_k_log2m_over_d": round(k * math.log2(m) / dim, 3),
            "decoder": dname, "trials": trials,
            "mean_top1": round(float(a.mean()), 4),
            "sd_top1": round(float(a.std(ddof=1)), 4) if trials > 1 else None,
            "per_trial_top1": [round(float(x), 4) for x in a],
        })
        print(json.dumps(rows[-1]), flush=True)
    return rows


def main():
    cells = [
        (1024, 1024, 89),   # ratio 0.869
        (1024, 1024, 102),  # ratio 0.996
        (1024, 4096, 74),   # ratio 0.867
        (1024, 4096, 85),   # ratio 0.996
        (2048, 1024, 179),  # ratio 0.874
        (2048, 1024, 204),  # ratio 0.996
    ]
    rows = []
    for dim, m, k in cells:
        rows += run_cell(dim, m, k)
    with open(OUT, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
