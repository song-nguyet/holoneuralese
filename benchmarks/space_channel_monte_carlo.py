"""Space-link stress study: independent channel realizations for vector capsules.

Scenarios approximate AWGN, erasure, impulsive radiation, burst interference,
and block fading. These are controlled channel models, not spacecraft data.
Each trial draws a new branch assignment and channel realization; fixed public
codebook/roles isolate channel effects. Output is JSONL, one record per trial.

Run: PYTHONPATH=src python benchmarks/space_channel_monte_carlo.py
"""
import json
import sys

import numpy as np

sys.path.insert(0, "src")
from holoneuralese.unitary_hrr import bind, deterministic_role_vector, sample_unitary_codebook, unbind

SEED = 20300101
D = 1024
LOADS = (16, 48)
N = 128
TRIALS_PER_SCENARIO = 500
SCENARIOS = ("clean", "awgn20db", "awgn10db", "awgn0db", "awgn-10db", "10pct_erasure",
             "cosmic_impulse", "16sample_burst", "20pct_block_fade")


def transmit(rng, cb, roles, k):
    ids = rng.choice(N, k, replace=False)
    x = sum((bind(roles[j], cb[i]) for j, i in enumerate(ids)), np.zeros(D))
    return ids, x


def channel(rng, x, scenario):
    y = x.copy()
    rms = np.linalg.norm(x) / np.sqrt(D)
    if scenario.startswith("awgn"):
        snr_db = int(scenario[4:-2])
        sigma = rms / (10 ** (snr_db / 20))
        y += rng.normal(0, sigma, D)
    elif scenario == "10pct_erasure":
        y[rng.random(D) < 0.10] = 0.0
    elif scenario == "cosmic_impulse":
        n = int(rng.integers(1, 5))
        ix = rng.choice(D, n, replace=False)
        y[ix] += rng.choice([-1.0, 1.0], n) * 30.0 * rms
    elif scenario == "16sample_burst":
        start = int(rng.integers(0, D-16))
        y[start:start+16] += rng.choice([-1.0, 1.0]) * 12.0 * rms
    elif scenario == "20pct_block_fade":
        ix = rng.choice(D, D//5, replace=False)
        y[ix] *= 0.1
    return y


def decode(y, roles, cb, ids, k):
    hit, cosines = 0, []
    for j, expected in enumerate(ids):
        z = unbind(roles[j], y)
        sims = cb @ z
        pred = int(np.argmax(sims))
        hit += int(pred == expected)
        cosines.append(float(sims[expected] / (np.linalg.norm(z)+1e-15)))
    return hit/k, float(np.mean(cosines))


def main():
    root = np.random.default_rng(SEED)
    _, cb = sample_unitary_codebook([f"space-concept-{i}" for i in range(N)], D, SEED)
    summary = {}
    cell = 0
    for k in LOADS:
      roles = [deterministic_role_vector(f"space-role-{j}", D, SEED) for j in range(k)]
      for scenario in SCENARIOS:
        scores, cosines = [], []
        rng = np.random.default_rng(SEED + 100003*cell); cell += 1
        for trial in range(TRIALS_PER_SCENARIO):
            ids, x = transmit(rng, cb, roles, k)
            y = channel(rng, x, scenario)
            acc, cosine = decode(y, roles, cb, ids, k)
            scores.append(acc); cosines.append(cosine)
            print(json.dumps({"kind": "trial", "scenario": scenario, "K": k,
                              "trial": trial, "top1": acc, "mean_target_cosine": cosine}), flush=True)
        a, c = np.asarray(scores), np.asarray(cosines)
        sd = float(a.std(ddof=1))
        row = {"kind": "scenario_summary", "scenario": scenario, "K": k,
               "trials": TRIALS_PER_SCENARIO, "branches": TRIALS_PER_SCENARIO*k,
               "top1": float(a.mean()), "trial_sd": sd,
               "ci95_normal": [float(max(0,a.mean()-1.96*sd/np.sqrt(len(a)))),
                               float(min(1,a.mean()+1.96*sd/np.sqrt(len(a))))],
               "mean_target_cosine": float(c.mean())}
        summary[f"K{k}:{scenario}"] = row
        print(json.dumps(row), flush=True)
    print("FINAL " + json.dumps({"seed": SEED, "dimension": D, "K": LOADS,
                                "codebook_size": N, "summary": summary}), flush=True)


if __name__ == "__main__":
    main()
