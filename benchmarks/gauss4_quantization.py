"""Gaussian Lloyd-Max g4 vs uniform i4 vs f16 capsule precision.

Paired trials (same capsule for all formats) at d=1024, M=256, weights
U(0.5,1): ratio ~0.875 (K=112, 4 trials) and ratio ~1.0 (K=128, 6 trials).
For each format we report mean round-trip cosine/MSE between original psi and
decoded psi, and mean per-capsule branch Top-1 under decode_all_residual with
greedy and refine_passes=8.  Output: gauss4_quantization_results.jsonl

Run:  PYTHONPATH=src python benchmarks/gauss4_quantization.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import (
    HolographicThoughtCapsule,
    cosine_similarity,
    decode_ntp_bytes,
    decode_ntp_uri,
    encode_ntp_bytes,
    encode_ntp_uri,
    sample_unitary_codebook,
)

OUT = os.path.join(os.path.dirname(__file__), "gauss4_quantization_results.jsonl")
SEED = 20270206
DIM, M = 1024, 256


def roundtrip(cap, fmt):
    if fmt == "f16":
        return decode_ntp_uri(encode_ntp_uri(cap))
    if fmt == "i4":
        return decode_ntp_bytes(encode_ntp_bytes(cap, bits=4))
    if fmt == "g4":
        return decode_ntp_bytes(encode_ntp_bytes(cap, bits="g4"))
    if fmt == "i8":
        return decode_ntp_bytes(encode_ntp_bytes(cap, bits=8))
    raise ValueError(fmt)


def main():
    names = [f"c{i}" for i in range(M)]
    _, cb = sample_unitary_codebook(names, DIM)
    rows = []
    for ki, (k, trials) in enumerate(((112, 4), (128, 6))):
        roles = [f"r{i}" for i in range(k)]
        stats = {f: {"cos": [], "mse": [], "greedy": [], "refine8": []}
                 for f in ("f16", "i8", "i4", "g4")}
        rng = np.random.default_rng(SEED + 97 * ki)
        for _ in range(trials):
            cap = HolographicThoughtCapsule(dim=DIM)
            idx = rng.choice(M, k, replace=False)
            ws = rng.uniform(0.5, 1.0, k)
            for i in range(k):
                cap.write_branch(roles[i], cb[idx[i]], float(ws[i]))
            for fmt in stats:
                dec, meta = roundtrip(cap, fmt)
                stats[fmt]["cos"].append(cosine_similarity(cap.psi, dec.psi))
                stats[fmt]["mse"].append(float(np.mean((cap.psi - dec.psi) ** 2)))
                g = dec.decode_all_residual(roles, names, cb)
                r = dec.decode_all_residual(roles, names, cb, refine_passes=8)
                stats[fmt]["greedy"].append(
                    sum(g[roles[i]][0] == names[idx[i]] for i in range(k)) / k)
                stats[fmt]["refine8"].append(
                    sum(r[roles[i]][0] == names[idx[i]] for i in range(k)) / k)
        for fmt in stats:
            s = stats[fmt]
            row = {
                "K": k, "dim": DIM, "codebook": M, "format": fmt, "trials": trials,
                "mean_cosine": round(float(np.mean(s["cos"])), 5),
                "mean_mse": round(float(np.mean(s["mse"])), 7),
                "greedy_top1": round(float(np.mean(s["greedy"])), 4),
                "refine8_top1": round(float(np.mean(s["refine8"])), 4),
                "refine8_per_trial": [round(float(x), 4) for x in s["refine8"]],
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
