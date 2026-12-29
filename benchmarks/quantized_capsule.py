"""Benchmark compact i4/i8 NTP1 capsule encodings vs float16.

For each (d, K, M) cell we build K unit-unitary branches from a unit-unitary
codebook of M concepts, write them into one capsule with weight 1.0, and
round-trip through ``encode_ntp_uri`` / ``decode_ntp_uri`` for each wire
precision: f16, i8, i4.  Reported per precision: URI length in chars, mean
cosine between original and decoded psi, and joint Top-1 over all K roles.

Run:  PYTHONPATH=src python benchmarks/quantized_capsule.py
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import (
    HolographicThoughtCapsule,
    cosine_similarity,
    decode_ntp_uri,
    encode_ntp_uri,
    sample_unitary_codebook,
)

OUT = os.path.join(os.path.dirname(__file__), "quantized_capsule_results.jsonl")


def run_cell(dim, k, m, trials=5, seed=20261229):
    rng = np.random.default_rng(seed)
    names = [f"c{i}" for i in range(m)]
    _, cb = sample_unitary_codebook(names, dim)
    roles = [f"r{i}" for i in range(k)]
    rows = []
    for label, bits in (("f16", None), ("i8", 8), ("i4", 4)):
        cos_sum = top1_sum = length_sum = 0
        t0 = time.perf_counter()
        for _ in range(trials):
            cap = HolographicThoughtCapsule(dim=dim)
            idx = rng.choice(m, k, replace=False)
            for i in range(k):
                cap.write_branch(roles[i], cb[idx[i]], 1.0)
            uri = encode_ntp_uri(cap, quantize_fp16=True, bits=bits)
            dec, meta = decode_ntp_uri(uri)
            cos_sum += cosine_similarity(cap.psi, dec.psi)
            out = dec.decode_all_residual(roles, names, cb)
            top1_sum += sum(out[roles[i]][0] == names[idx[i]] for i in range(k))
            length_sum += len(uri)
        rows.append({
            "dim": dim, "k": k, "m": m, "precision": label, "trials": trials,
            "uri_chars_mean": round(length_sum / trials, 1),
            "cosine_mean": round(cos_sum / trials, 4),
            "joint_top1": round(top1_sum / (trials * k), 4),
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        })
    return rows


def main():
    cells = [(1024, 16, 256), (1024, 32, 256), (1024, 64, 256)]
    with open(OUT, "w", encoding="utf-8") as fh:
        for dim, k, m in cells:
            for row in run_cell(dim, k, m):
                fh.write(json.dumps(row) + "\n")
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
