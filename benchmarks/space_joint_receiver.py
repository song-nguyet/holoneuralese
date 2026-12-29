"""Space-link channel experiment: single-role vs joint residual receiver, with/without MAD winsorization.

Controlled synthetic channel models (AWGN, sparse impulse, burst, block fade)
from the earlier space-link studies, now comparing four receiver pipelines:

  single_raw          - unbind each role, argmax cosine (original receiver)
  single_winsor4      - MAD 4-sigma coordinate winsorization + single-role decode
  joint_greedy        - decode_all_residual greedy (no denoiser)
  joint_greedy_w4     - MAD 4-sigma winsorization + decode_all_residual greedy
  joint_refine8_w4    - MAD 4-sigma winsorization + decode_all_residual refine_passes=8

D=1024, codebook N=128, K in {16,48}, fixed seeds, TRIALS per cell.
All trials are independent seeded draws of branch assignment and channel
realization; these are synthetic stressors, not RF/spacecraft data.
Output: space_joint_receiver_results.jsonl

Run:  PYTHONPATH=src python benchmarks/space_joint_receiver.py
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import (
    HolographicThoughtCapsule,
    bind,
    sample_unitary_codebook,
    winsorize_channel_impulses,
)
from holoneuralese.unitary_hrr import deterministic_role_vector

OUT = os.path.join(os.path.dirname(__file__), "space_joint_receiver_results.jsonl")
SEED = 20300102
D = 1024
N = 128
KS = (16, 48)
TRIALS = 50
SCENARIOS = ("clean", "awgn0db", "awgn-10db", "cosmic_impulse", "16sample_burst", "20pct_block_fade")


def apply_channel(rng, x, scenario):
    y = x.copy()
    rms = np.linalg.norm(x) / np.sqrt(D)
    if scenario == "awgn0db":
        y += rng.normal(0, rms, D)
    elif scenario == "awgn-10db":
        y += rng.normal(0, rms * 10 ** (10 / 20), D)
    elif scenario == "cosmic_impulse":
        ix = rng.choice(D, int(rng.integers(1, 5)), replace=False)
        y[ix] += rng.choice([-1.0, 1.0], len(ix)) * 30.0 * rms
    elif scenario == "16sample_burst":
        i = int(rng.integers(D - 16))
        y[i:i + 16] += rng.choice([-1.0, 1.0]) * 12.0 * rms
    elif scenario == "20pct_block_fade":
        ix = rng.choice(D, D // 5, replace=False)
        y[ix] *= 0.1
    return y


def _bootstrap_ci(values, rng, n_boot=2000):
    arr = np.asarray(values)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return [round(float(np.percentile(means, 2.5)), 4),
            round(float(np.percentile(means, 97.5)), 4)]


def main():
    names = [f"space-concept-{i}" for i in range(N)]
    _, cb = sample_unitary_codebook(names, D, SEED)
    rows = []
    cell = 0
    for k in KS:
        roles = [f"space-role-{j}" for j in range(k)]
        for scenario in SCENARIOS:
            rng = np.random.default_rng(SEED + 100003 * cell)
            cell += 1
            acc = {d: [] for d in ("single_raw", "single_winsor4", "joint_greedy",
                                   "joint_greedy_w4", "joint_refine8_w4")}
            ms = {d: 0.0 for d in acc}
            for _ in range(TRIALS):
                ids = rng.choice(N, k, replace=False)
                x = sum((bind(deterministic_role_vector(roles[j], D, SEED), cb[ids[j]])
                         for j in range(k)), np.zeros(D))
                y = apply_channel(rng, x, scenario)
                yw = winsorize_channel_impulses(y, 4.0)

                cap = HolographicThoughtCapsule(dim=D, namespace_seed=SEED)
                t0 = time.perf_counter()
                cap.psi = y
                s = sum(int(np.argmax(cb @ cap.read_branch(roles[j]))) == ids[j]
                        for j in range(k)) / k
                ms["single_raw"] += time.perf_counter() - t0
                acc["single_raw"].append(s)

                t0 = time.perf_counter()
                cap.psi = yw
                s = sum(int(np.argmax(cb @ cap.read_branch(roles[j]))) == ids[j]
                        for j in range(k)) / k
                ms["single_winsor4"] += time.perf_counter() - t0
                acc["single_winsor4"].append(s)

                for dname, arr, kwargs in (
                    ("joint_greedy", y, {}),
                    ("joint_greedy_w4", yw, {}),
                    ("joint_refine8_w4", yw, {"refine_passes": 8}),
                ):
                    t0 = time.perf_counter()
                    cap.psi = arr
                    out = cap.decode_all_residual(roles, names, cb, **kwargs)
                    ms[dname] += time.perf_counter() - t0
                    acc[dname].append(sum(out[roles[j]][0] == names[ids[j]]
                                          for j in range(k)) / k)

            ci_rng = np.random.default_rng(SEED + 7)
            for dname in acc:
                a = np.asarray(acc[dname])
                row = {
                    "K": k, "scenario": scenario, "decoder": dname,
                    "trials": TRIALS, "dim": D, "codebook": N,
                    "mean_top1": round(float(a.mean()), 4),
                    "sd_top1": round(float(a.std(ddof=1)), 4),
                    "ci95_boot": _bootstrap_ci(acc[dname], ci_rng),
                    "ms_per_capsule": round(1e3 * ms[dname] / TRIALS, 1),
                }
                rows.append(row)
                print(json.dumps(row), flush=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
