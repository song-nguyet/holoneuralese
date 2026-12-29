"""Capacity study on a text-derived Bochner codebook (library semantic encoder).

Uses BochnerUnitaryEncoder(dim=1024) + lightweight_text_embedding on 128
distinct 3-word concepts (sorted-word combinations to avoid bag-of-words
permutation duplicates).  Unlike random unit-unitary codebooks, these vectors
are correlated (shared words + hashed text features), so the study checks
whether the joint residual decoder's capacity advantage survives a correlated,
deterministic codebook produced by the shipped semantic pipeline.

d=1024, M=128, K in {16,32,48,64,96}, weights 1.0, fp16 URI round-trip,
5 trials/cell.  Decoders: single-role unbind, greedy joint, refine8.
Output: text_codebook_capacity_results.jsonl

Run:  PYTHONPATH=src python benchmarks/text_codebook_capacity.py
"""
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import (
    HolographicThoughtCapsule,
    decode_ntp_uri,
    encode_ntp_uri,
)
from holoneuralese.semantic_rff import BochnerUnitaryEncoder

OUT = os.path.join(os.path.dirname(__file__), "text_codebook_capacity_results.jsonl")
SEED = 20270102
DIM = 1024
M = 128
TRIALS = 5
WORDS = [
    "alpha", "bravo", "delta", "echo", "flux", "gamma", "hotel", "india",
    "juliet", "kilo", "lima", "mike", "nova", "oscar", "papa", "quebec",
    "romeo", "sierra", "tango", "uniform", "victor", "whiskey", "xray",
    "yankee", "zulu", "amber", "birch", "cedar", "dune", "ember", "frost",
    "grove",
]


def main():
    enc = BochnerUnitaryEncoder(dim=DIM)
    all_phrases = [" ".join(c) for c in itertools.combinations(WORDS, 3)]
    rng = np.random.default_rng(SEED)
    phrases = list(rng.choice(all_phrases, M, replace=False))
    cb = np.vstack([enc.encode_text(p) for p in phrases])
    gram = np.clip(cb @ cb.T, -1.0, 1.0)
    np.fill_diagonal(gram, 0.0)
    names = [f"p{i}" for i in range(M)]
    rows = [{
        "kind": "codebook_stats", "dim": DIM, "codebook": M, "encoder": "BochnerUnitaryEncoder",
        "mean_abs_offdiag_cosine": round(float(np.abs(gram).mean()), 4),
        "max_abs_offdiag_cosine": round(float(np.abs(gram).max()), 4),
        "p95_abs_offdiag_cosine": round(float(np.percentile(np.abs(gram), 95)), 4),
    }]
    print(json.dumps(rows[-1]), flush=True)
    for ki, k in enumerate((16, 32, 48, 64, 96)):
        roles = [f"r{i}" for i in range(k)]
        acc = {"single": [], "greedy": [], "refine8": []}
        cell_rng = np.random.default_rng(SEED + 97 * ki)
        for _ in range(TRIALS):
            cap = HolographicThoughtCapsule(dim=DIM)
            idx = cell_rng.choice(M, k, replace=False)
            for i in range(k):
                cap.write_branch(roles[i], cb[idx[i]], 1.0)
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
                "kind": "cell", "dim": DIM, "codebook": M, "k": k,
                "decoder": dname, "trials": TRIALS,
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
