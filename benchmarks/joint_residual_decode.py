"""Benchmark joint residual decoding vs. independent single-role decoding.

For each (d, K, M) cell we build a unit-unitary codebook of M concepts, write
K role branches with random weights in [0.5, 1.0], round-trip through the
fp16 NTP1 URI (as shipped), and compare:

  single : argmax cosine of ``cap.read_branch(role)`` against the codebook
  joint  : ``cap.decode_all_residual(roles, names, cb)`` (cross-talk cancel)

Output is one JSON line per cell with mean Top-1 over trials and timing.
Run:  PYTHONPATH=src python benchmarks/joint_residual_decode.py
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import (
    HolographicThoughtCapsule,
    decode_ntp_uri,
    encode_ntp_uri,
    sample_unitary_codebook,
)

OUT = os.path.join(os.path.dirname(__file__), "joint_residual_decode_results.jsonl")


def run_cell(dim, k, m, trials=5, seed=20261229):
    rng = np.random.default_rng(seed)
    names = [f"c{i}" for i in range(m)]
    _, cb = sample_unitary_codebook(names, dim)
    roles = [f"r{i}" for i in range(k)]
    single = joint = 0
    t_single = t_joint = 0.0
    n = 0
    for _ in range(trials):
        cap = HolographicThoughtCapsule(dim=dim)
        idx = rng.choice(m, k, replace=False)
        ws = rng.uniform(0.5, 1.0, k)
        for i in range(k):
            cap.write_branch(roles[i], cb[idx[i]], float(ws[i]))
        cap, _ = decode_ntp_uri(encode_ntp_uri(cap, quantize_fp16=True))
        t0 = time.perf_counter()
        for i in range(k):
            single += int(np.argmax(cb @ cap.read_branch(roles[i]))) == idx[i]
        t_single += time.perf_counter() - t0
        t0 = time.perf_counter()
        out = cap.decode_all_residual(roles, names, cb)
        t_joint += time.perf_counter() - t0
        joint += sum(out[roles[i]][0] == names[idx[i]] for i in range(k))
        n += k
    return {
        "dim": dim, "k": k, "m": m, "trials": trials, "branches": n,
        "single_top1": round(single / n, 4),
        "joint_top1": round(joint / n, 4),
        "single_ms_per_capsule": round(1e3 * t_single / trials, 2),
        "joint_ms_per_capsule": round(1e3 * t_joint / trials, 2),
    }


def main():
    cells = [(1024, 32, 256), (1024, 48, 256), (1024, 64, 256), (1024, 96, 256),
             (4096, 128, 512), (4096, 192, 512)]
    with open(OUT, "w", encoding="utf-8") as fh:
        for dim, k, m in cells:
            row = run_cell(dim, k, m)
            fh.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
