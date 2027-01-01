"""Library API benchmark: robust trimmed CCA bridge under poisoned anchors.

Synthetic shared-latent nuisance setup similar to ``benchmarks/cca_bridge.py``
with a fraction of receiver anchors replaced by random unit vectors. Compares
plain ``CCAHeterogeneousBridge.fit`` with ``robust=True`` iterative trimming.
Synthetic only; not a substitute for real model embeddings.

Run:  PYTHONPATH=src python benchmarks/robust_cca_bridge.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import CCAHeterogeneousBridge

OUT = os.path.join(os.path.dirname(__file__), "robust_cca_bridge_results.jsonl")
SEED = 20300111
TRIALS = 10
N_TEST = 256
LATENT_DIM = 16
SHRINKAGE = 0.05
SENDER_NUISANCE = 0.2
RECEIVER_NUISANCE = 1.0


def normalize(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-15)


def orthogonal(rng, d):
    q, r = np.linalg.qr(rng.normal(size=(d, d)))
    return q @ np.diag(np.sign(np.diag(r)))


def make_split(rng, n, d, q, poison=0.0):
    latent = rng.normal(size=(n, LATENT_DIM))
    a = np.zeros((n, d))
    b = np.zeros((n, d))
    a[:, :LATENT_DIM] = latent
    b[:, :LATENT_DIM] = latent
    a[:, LATENT_DIM:] = SENDER_NUISANCE * rng.normal(
        size=(n, d - LATENT_DIM)
    )
    b[:, LATENT_DIM:] = RECEIVER_NUISANCE * rng.normal(
        size=(n, d - LATENT_DIM)
    )
    n_bad = int(round(poison * n))
    if n_bad:
        b[:n_bad] = rng.normal(size=(n_bad, d))
    return normalize(a), normalize(b @ q)


def cca_cosine(bridge, a_test, b_test):
    sender = bridge.sender_to_bus(a_test)
    receiver = bridge.receiver_to_bus(b_test)
    return float(np.mean(np.sum(sender * receiver, axis=1)))


def main():
    rows = []
    cell = 0
    for d in (64, 128):
        n_anchor = 2 * d
        for poison in (0.0, 0.2, 0.3):
            plain_cos, robust_cos, inliers = [], [], []
            for trial in range(TRIALS):
                rng = np.random.default_rng(
                    SEED + cell * 1009 + trial * 9176
                )
                q = orthogonal(rng, d)
                a_tr, b_tr = make_split(
                    rng, n_anchor, d, q, poison=poison
                )
                a_te, b_te = make_split(rng, N_TEST, d, q)
                plain = CCAHeterogeneousBridge.fit(
                    a_tr, b_tr, rank=LATENT_DIM, shrinkage=SHRINKAGE
                )
                robust = CCAHeterogeneousBridge.fit(
                    a_tr, b_tr, rank=LATENT_DIM, shrinkage=SHRINKAGE,
                    robust=True,
                )
                plain_cos.append(cca_cosine(plain, a_te, b_te))
                robust_cos.append(cca_cosine(robust, a_te, b_te))
                inliers.append(robust.inlier_fraction)
            row = {
                "dim": d, "anchors": n_anchor, "poison_fraction": poison,
                "rank": LATENT_DIM, "trials": TRIALS,
                "test_pairs_per_trial": N_TEST,
                "shrinkage": SHRINKAGE, "trim_fraction": 0.25,
                "trim_iters": 4,
                "plain_cca_cosine": round(float(np.mean(plain_cos)), 4),
                "robust_cca_cosine": round(float(np.mean(robust_cos)), 4),
                "robust_gain": round(
                    float(np.mean(robust_cos) - np.mean(plain_cos)), 4
                ),
                "robust_inlier_fraction": round(
                    float(np.mean(inliers)), 4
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
