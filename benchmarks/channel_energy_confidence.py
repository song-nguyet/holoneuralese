"""Behaviour of explained-energy confidence under synthetic channel noise.

Uses the space-link receiver setup: d=1024, codebook N=128, K=48, roles from
seed 20300102, 20 trials/cell.  Applies 4-sigma MAD winsorization then
decode_all_residual_report(refine_passes=8) for clean / AWGN 0 dB / cosmic
impulse / 16-sample burst channels, and also random-noise capsules.

Reports branch Top-1, explained_energy_fraction, and the fraction accepted by
globally_consistent at tolerance 0.99 (default) and 0.65 (illustrative lower
threshold).  Output: channel_energy_confidence_results.jsonl

Run:  PYTHONPATH=src python benchmarks/channel_energy_confidence.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import (
    HolographicThoughtCapsule,
    bind,
    sample_unitary_codebook,
    winsorize_channel_impulses,
)
from holoneuralese.unitary_hrr import deterministic_role_vector

OUT = os.path.join(os.path.dirname(__file__), "channel_energy_confidence_results.jsonl")
D = 1024
N = 128
K = 48
TRIALS = 20
SEED = 20300102


def apply_channel(rng, x, name):
    y = x.copy()
    rms = np.linalg.norm(x) / np.sqrt(D)
    if name == "awgn0db":
        y += rng.normal(0, rms, D)
    elif name == "cosmic_impulse":
        ix = rng.choice(D, int(rng.integers(1, 5)), replace=False)
        y[ix] += rng.choice([-1.0, 1.0], len(ix)) * 30.0 * rms
    elif name == "16sample_burst":
        i = int(rng.integers(D - 16))
        y[i:i + 16] += rng.choice([-1.0, 1.0]) * 12.0 * rms
    return y


def main():
    names = [f"space-concept-{i}" for i in range(N)]
    _, cb = sample_unitary_codebook(names, D, SEED)
    roles = [f"space-role-{j}" for j in range(K)]
    rows = []
    for ci, ch in enumerate(("clean", "awgn0db", "cosmic_impulse", "16sample_burst")):
        accs, fracs, acc99, acc65 = [], [], [], []
        for t in range(TRIALS):
            rng = np.random.default_rng(1000 + 101 * ci + t)
            ids = rng.choice(N, K, replace=False)
            x = sum((bind(deterministic_role_vector(roles[j], D, SEED), cb[ids[j]])
                     for j in range(K)), np.zeros(D))
            y = winsorize_channel_impulses(apply_channel(rng, x, ch), 4.0)
            cap = HolographicThoughtCapsule(dim=D, namespace_seed=SEED)
            cap.psi = y
            rep = cap.decode_all_residual_report(
                roles, names, cb, min_cosine=0.5, refine_passes=8, energy_tolerance=0.99
            )
            acc = sum(rep["decoded"][roles[j]]["concept"] == names[ids[j]]
                      for j in range(K)) / K
            e = rep["explained_energy_fraction"]
            accs.append(acc); fracs.append(e)
            acc99.append(e >= 0.99); acc65.append(e >= 0.65)
        row = {
            "channel": ch, "K": K, "trials": TRIALS, "dim": D, "codebook": N,
            "mean_top1": round(float(np.mean(accs)), 4),
            "min_energy": round(float(min(fracs)), 4),
            "max_energy": round(float(max(fracs)), 4),
            "consistent_at_0.99": sum(acc99), "consistent_at_0.65": sum(acc65),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)

    # random-noise capsules (no true branches)
    noise_frac, noise_99, noise_65 = [], [], []
    for t in range(TRIALS):
        rng = np.random.default_rng(5000 + t)
        cap = HolographicThoughtCapsule(dim=D)
        cap.psi = rng.normal(size=D)
        rep = cap.decode_all_residual_report(
            roles, names, cb, min_cosine=0.5, refine_passes=8, energy_tolerance=0.99
        )
        e = rep["explained_energy_fraction"]
        noise_frac.append(e); noise_99.append(e >= 0.99); noise_65.append(e >= 0.65)
    row = {
        "channel": "random_noise", "K": K, "trials": TRIALS, "dim": D, "codebook": N,
        "mean_top1": 0.0,
        "min_energy": round(float(min(noise_frac)), 4),
        "max_energy": round(float(max(noise_frac)), 4),
        "consistent_at_0.99": sum(noise_99), "consistent_at_0.65": sum(noise_65),
    }
    rows.append(row)
    print(json.dumps(row), flush=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
