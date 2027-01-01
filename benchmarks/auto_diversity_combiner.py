"""Hybrid auto diversity combiner benchmark (mean/median per coordinate).

Compares coordinate-wise ``auto`` combining (choose median where the largest
inter-copy gap at a coordinate exceeds auto_gap_factor=8 times the global
median gap, otherwise mean; 3-copy g3, per-copy 4-sigma winsorization,
refine8) against fixed mean/median and a single f16 frame at d=1024, M=128,
K=48, 15 trials/cell across correlated/independent AWGN and burst cells.

Owner-run synthetic simulation; not independent replication and not RF data.

Output: benchmarks/auto_diversity_combiner_results.jsonl
Run:    PYTHONPATH=src python benchmarks/auto_diversity_combiner.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import (
    HolographicThoughtCapsule,
    bind,
    decode_capsule_diverse,
    decode_ntp_bytes,
    encode_ntp_bytes,
    sample_unitary_codebook,
)
from holoneuralese.unitary_hrr import deterministic_role_vector

OUT = os.path.join(os.path.dirname(__file__), "auto_diversity_combiner_results.jsonl")
SEED = 20300102
D, M, K = 1024, 128, 48
TRIALS = 15
AUTO_GAP_FACTOR = 8.0


def burst(rng, psi, length, amp):
    y = psi.copy()
    rms = np.linalg.norm(psi) / np.sqrt(D)
    start = int(rng.integers(D - length + 1))
    sign = 1.0 if rng.random() < 0.5 else -1.0
    y[start:start + length] += sign * amp * rms
    return y


def make_cap(psi, roles):
    cap = HolographicThoughtCapsule(dim=D, namespace_seed=SEED)
    cap.psi = psi
    cap.manifest_roles = list(roles)
    return cap


def main():
    names = [f"space-concept-{i}" for i in range(M)]
    _, cb = sample_unitary_codebook(names, D, SEED)
    roles = [f"space-role-{j}" for j in range(K)]
    cells = [
        ("awgn", {"snr_db": 0.0, "noise_correlation": 0.0}),
        ("awgn", {"snr_db": 0.0, "noise_correlation": 0.5}),
        ("awgn", {"snr_db": -6.0, "noise_correlation": 0.0}),
        ("awgn", {"snr_db": -10.0, "noise_correlation": 0.0}),
        ("burst", {"burst_length": 64, "amplitude_x_rms": 12.0}),
        ("burst", {"burst_length": 128, "amplitude_x_rms": 12.0}),
        ("burst", {"burst_length": 256, "amplitude_x_rms": 12.0}),
        ("burst_overlap", {"burst_length": 64, "amplitude_x_rms": 12.0,
                           "overlap_fraction": 1.0}),
    ]
    receivers = (
        "f16_x1", "g3_x3_mean", "g3_x3_median", "g3_x3_auto8",
    )
    rows = []
    for cell_index, (block, params) in enumerate(cells):
        acc = {name: [] for name in receivers}
        for trial in range(TRIALS):
            rng = np.random.default_rng(
                SEED + 17011 * cell_index + 107 * trial
            )
            ids = rng.choice(M, K, replace=False)
            x = sum(
                (bind(deterministic_role_vector(roles[j], D, SEED),
                      cb[int(ids[j])]) for j in range(K)),
                np.zeros(D),
            )
            source = make_cap(x, roles)
            f16_tx, _ = decode_ntp_bytes(encode_ntp_bytes(source))
            g3_tx, _ = decode_ntp_bytes(
                encode_ntp_bytes(source, bits="g3")
            )
            truth = {roles[j]: names[int(ids[j])] for j in range(K)}
            rms = np.linalg.norm(g3_tx.psi) / np.sqrt(D)
            if block == "awgn":
                sigma = rms / (10.0 ** (params["snr_db"] / 20.0))
                rho = params["noise_correlation"]
                common = rng.normal(0.0, 1.0, D)
                noises = []
                for _ in range(3):
                    ind = rng.normal(0.0, 1.0, D)
                    noises.append(
                        sigma * (
                            np.sqrt(rho) * common
                            + np.sqrt(max(0.0, 1.0 - rho)) * ind
                        )
                    )
                f16_recv = make_cap(
                    f16_tx.psi + rng.normal(0.0, sigma, D), roles
                )
            elif block == "burst_overlap":
                length = params["burst_length"]
                amp = params["amplitude_x_rms"]
                base = burst(rng, g3_tx.psi, length, amp)
                noises = [base - g3_tx.psi] * 3
                f16_recv = make_cap(
                    burst(rng, f16_tx.psi, length, amp), roles
                )
            else:
                length = params["burst_length"]
                amp = params["amplitude_x_rms"]
                noises = [
                    burst(rng, g3_tx.psi, length, amp) - g3_tx.psi
                    for _ in range(3)
                ]
                f16_recv = make_cap(
                    burst(rng, f16_tx.psi, length, amp), roles
                )
            caps = [make_cap(g3_tx.psi + noise, roles) for noise in noises]
            for name, cap_list, method, factor in (
                ("f16_x1", [f16_recv], "mean", 8.0),
                ("g3_x3_mean", caps, "mean", 8.0),
                ("g3_x3_median", caps, "median", 8.0),
                ("g3_x3_auto8", caps, "auto", AUTO_GAP_FACTOR),
            ):
                out = decode_capsule_diverse(
                    cap_list, names, cb, roles,
                    method=method, winsorize_each_sigma=4.0,
                    refine_passes=8, auto_gap_factor=factor,
                )
                acc[name].append(
                    sum(out[roles[j]][0] == truth[roles[j]]
                        for j in range(K)) / K
                )
        mean_arr = np.asarray(acc["g3_x3_mean"])
        median_arr = np.asarray(acc["g3_x3_median"])
        auto_arr = np.asarray(acc["g3_x3_auto8"])
        best_fixed = max(float(np.mean(mean_arr)), float(np.mean(median_arr)))
        row = {
            "experiment": "auto_diversity_combiner", "block": block,
            **params, "dim": D, "codebook": M, "K": K, "trials": TRIALS,
            "auto_gap_factor": AUTO_GAP_FACTOR,
            "receivers": {
                name: {
                    "mean_top1": round(float(np.mean(vals)), 4),
                    "sd_top1": round(float(np.std(vals, ddof=1)), 4),
                    "per_trial_top1": [round(float(v), 4) for v in vals],
                }
                for name, vals in acc.items()
            },
            "paired_auto_minus_mean_pp": round(
                100.0 * float(np.mean(auto_arr - mean_arr)), 2
            ),
            "paired_auto_minus_median_pp": round(
                100.0 * float(np.mean(auto_arr - median_arr)), 2
            ),
            "paired_auto_minus_f16_pp": round(
                100.0 * float(np.mean(auto_arr - np.asarray(acc["f16_x1"]))), 2
            ),
            "auto_minus_best_fixed_cell_pp": round(
                100.0 * (float(np.mean(auto_arr)) - best_fixed), 2
            ),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
