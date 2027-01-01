"""Library API benchmark: rank-truncated CCA bridge under receiver nuisance.

Synthetic paired-anchor scenario: a shared low-dimensional latent occupies the
first ``LATENT_DIM`` coordinates while receiver rows carry much larger
independent nuisance energy in the remaining coordinates.  Compares centered
``ProcrustesHeterogeneousBridge`` against ``CCAHeterogeneousBridge`` with
explicit rank/shrinkage.  Synthetic only; not a substitute for real model
embeddings, and the existing real-embedding studies show CCA effects depend on
domain, rank and sample size.

Run:  PYTHONPATH=src python benchmarks/cca_bridge.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import CCAHeterogeneousBridge, ProcrustesHeterogeneousBridge

OUT = os.path.join(os.path.dirname(__file__), "cca_bridge_results.jsonl")
SEED = 20300109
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


def make_split(rng, n, d, q):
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
    return normalize(a), normalize(b @ q)


def main():
    rows = []
    cell = 0
    for d in (48, 64):
        for n_anchor in (64, 128, 256):
            procrustes_cos, cca_cos, top_corr = [], [], []
            for trial in range(TRIALS):
                rng = np.random.default_rng(
                    SEED + cell * 1009 + trial * 9176
                )
                q = orthogonal(rng, d)
                a_tr, b_tr = make_split(rng, n_anchor, d, q)
                a_te, b_te = make_split(rng, N_TEST, d, q)
                centered = ProcrustesHeterogeneousBridge.fit(
                    a_tr, b_tr, center=True
                )
                pred = centered.bus_to_receiver(
                    centered.sender_to_bus(a_te)
                )
                procrustes_cos.append(
                    float(np.mean(np.sum(pred * b_te, axis=1)))
                )
                cca = CCAHeterogeneousBridge.fit(
                    a_tr, b_tr, rank=LATENT_DIM, shrinkage=SHRINKAGE
                )
                sender = cca.sender_to_bus(a_te)
                receiver = cca.receiver_to_bus(b_te)
                cca_cos.append(
                    float(np.mean(np.sum(sender * receiver, axis=1)))
                )
                top_corr.append(float(np.mean(
                    cca.canonical_correlations[:LATENT_DIM]
                )))
            row = {
                "dim": d, "anchors": n_anchor, "rank": LATENT_DIM,
                "trials": TRIALS, "test_pairs_per_trial": N_TEST,
                "sender_nuisance": SENDER_NUISANCE,
                "receiver_nuisance": RECEIVER_NUISANCE,
                "shrinkage": SHRINKAGE,
                "procrustes_centered_cosine": round(
                    float(np.mean(procrustes_cos)), 4
                ),
                "cca_cosine": round(float(np.mean(cca_cos)), 4),
                "cca_gain": round(
                    float(np.mean(cca_cos) - np.mean(procrustes_cos)), 4
                ),
                "mean_top_rank_canonical_corr": round(
                    float(np.mean(top_corr)), 4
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
