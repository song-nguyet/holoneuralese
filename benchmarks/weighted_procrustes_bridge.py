"""Library API benchmark: weighted ProcrustesBridge under poisoned anchors.

Same synthetic orthogonal-ground-truth setup as
``benchmarks/robust_procrustes_bridge.py`` but comparing an unweighted fit
against ``fit(..., sample_weight=...)`` that gives corrupted anchors a small
positive weight.  Synthetic only; not a substitute for real model embeddings.

Run:  PYTHONPATH=src python benchmarks/weighted_procrustes_bridge.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import ProcrustesHeterogeneousBridge

OUT = os.path.join(os.path.dirname(__file__), "weighted_procrustes_bridge_results.jsonl")
SEED = 20300107
TRIALS = 10
NOISE = 0.03
N_TEST = 256
POISON_WEIGHT = 0.05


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
            plain_cos, weighted_cos, robust_weighted_cos = [], [], []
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
                weights = np.ones(n_anchor)
                if n_bad:
                    weights[:n_bad] = POISON_WEIGHT
                plain = ProcrustesHeterogeneousBridge.fit(a_tr, b_tr)
                weighted = ProcrustesHeterogeneousBridge.fit(
                    a_tr, b_tr, sample_weight=weights
                )
                robust_weighted = ProcrustesHeterogeneousBridge.fit(
                    a_tr, b_tr, sample_weight=weights, robust=True
                )
                plain_cos.append(score(a_te, b_te, plain.w_ortho))
                weighted_cos.append(score(a_te, b_te, weighted.w_ortho))
                robust_weighted_cos.append(
                    score(a_te, b_te, robust_weighted.w_ortho)
                )
            row = {
                "dim": d, "anchors": 2 * d, "poison_fraction": poison,
                "trials": TRIALS, "noise": NOISE, "test_pairs_per_trial": N_TEST,
                "poison_weight": POISON_WEIGHT,
                "plain_cosine": round(float(np.mean(plain_cos)), 4),
                "weighted_cosine": round(float(np.mean(weighted_cos)), 4),
                "robust_weighted_cosine": round(
                    float(np.mean(robust_weighted_cos)), 4
                ),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
            cell += 1
    with open(OUT, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
