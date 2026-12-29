"""Library API benchmark: robust trimmed ProcrustesBridge under poisoned anchors.

Same synthetic orthogonal-ground-truth setup as
``benchmarks/alignment_anchor_poisoning.py`` but calling the shipped
``ProcrustesHeterogeneousBridge.fit(..., robust=True)`` instead of a local
trimmed routine.  Synthetic only; not a substitute for real model embeddings.

Run:  PYTHONPATH=src python benchmarks/robust_procrustes_bridge.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import ProcrustesHeterogeneousBridge

OUT = os.path.join(os.path.dirname(__file__), "robust_procrustes_bridge_results.jsonl")
SEED = 20300105
TRIALS = 10
NOISE = 0.03
N_TEST = 256


def normalize(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-15)


def orthogonal(rng, d):
    q, r = np.linalg.qr(rng.normal(size=(d, d)))
    return q @ np.diag(np.sign(np.diag(r)))


def score(a, b, w):
    mapped = normalize(a @ w)
    return float(np.mean(np.sum(mapped * b, axis=1)))


def main():
    rows = []
    cell = 0
    for d in (64, 128):
        for poison in (0.0, 0.2, 0.3):
            plain_cos, robust_cos, inliers = [], [], []
            for trial in range(TRIALS):
                rng = np.random.default_rng(SEED + cell * 1009 + trial * 9176)
                q = orthogonal(rng, d)
                n_anchor = 2 * d
                a_tr = normalize(rng.normal(size=(n_anchor, d)))
                b_tr = normalize(a_tr @ q + NOISE * rng.normal(size=(n_anchor, d)))
                n_bad = int(round(poison * n_anchor))
                if n_bad:
                    b_tr[:n_bad] = normalize(rng.normal(size=(n_bad, d)))
                a_te = normalize(rng.normal(size=(N_TEST, d)))
                b_te = normalize(a_te @ q + NOISE * rng.normal(size=(N_TEST, d)))
                plain = ProcrustesHeterogeneousBridge.fit(a_tr, b_tr)
                robust = ProcrustesHeterogeneousBridge.fit(a_tr, b_tr, robust=True)
                plain_cos.append(score(a_te, b_te, plain.w_ortho))
                robust_cos.append(score(a_te, b_te, robust.w_ortho))
                inliers.append(robust.inlier_fraction)
            row = {
                "dim": d, "anchors": 2 * d, "poison_fraction": poison,
                "trials": TRIALS, "noise": NOISE, "test_pairs_per_trial": N_TEST,
                "plain_cosine": round(float(np.mean(plain_cos)), 4),
                "robust_cosine": round(float(np.mean(robust_cos)), 4),
                "robust_inlier_fraction": round(float(np.mean(inliers)), 4),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
            cell += 1
    with open(OUT, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
