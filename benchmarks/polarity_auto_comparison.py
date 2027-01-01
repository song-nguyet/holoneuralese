"""Polarity diversity combiner interaction: mean vs auto/median vs polarity_mean.

Documents a failure mode: with alternating-polarity x3 copies, a large
common-mode noise component produces an outlier-like gap at each coordinate,
so gap-based ``auto``/median selects the median (corrupted) value instead of
cancelling the common component. ``polarity_mean`` uses balanced weights from
polarity metadata to cancel common-mode noise exactly (1/4,1/2,1/4 for
[+,-,+]); MCP/CLI reject ``auto`` for mixed-polarity URIs.

Synthetic owner-run simulation, d=1024, M=128, K=48, 10 trials/cell; not RF
data and not independent replication.

Output: benchmarks/polarity_auto_comparison_results.jsonl
Run:    PYTHONPATH=src python benchmarks/polarity_auto_comparison.py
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

OUT = os.path.join(
    os.path.dirname(__file__), "polarity_auto_comparison_results.jsonl"
)
SEED = 20300102
D, M, K = 1024, 128, 48
TRIALS = 10
POLARITIES = [1, -1, 1]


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
        ("awgn", 0.0, 0.5),
        ("awgn", 0.0, 0.9),
        ("awgn", 0.0, 1.0),
        ("awgn", -6.0, 0.9),
        ("awgn", -6.0, 1.0),
    ]
    receivers = (
        "g3_x2_mean",
        "g3_x3_mean_alt",
        "g3_x3_median_alt",
        "g3_x3_auto_alt",
        "g3_x3_polarity_mean_alt",
    )
    rows = []
    for cell_index, (block, snr_db, rho) in enumerate(cells):
        acc = {name: [] for name in receivers}
        for trial in range(TRIALS):
            rng = np.random.default_rng(
                SEED + 21011 * cell_index + 131 * trial
            )
            ids = rng.choice(M, K, replace=False)
            x = sum(
                (bind(deterministic_role_vector(roles[j], D, SEED),
                      cb[int(ids[j])]) for j in range(K)),
                np.zeros(D),
            )
            source = make_cap(x, roles)
            g3_tx, _ = decode_ntp_bytes(
                encode_ntp_bytes(source, bits="g3")
            )
            truth = {roles[j]: names[int(ids[j])] for j in range(K)}
            rms = np.linalg.norm(g3_tx.psi) / np.sqrt(D)
            sigma = rms / (10.0 ** (snr_db / 20.0))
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
            # Aligned alternating-polarity copies: noise sign flips on odd
            # copies (+,-,+), as after NTP1 pol=-1 decode.
            caps = [
                make_cap(
                    g3_tx.psi + (1.0 if i % 2 == 0 else -1.0) * noises[i],
                    roles,
                )
                for i in range(3)
            ]
            settings = {
                "g3_x2_mean": (caps[:2], "mean", None),
                "g3_x3_mean_alt": (caps, "mean", None),
                "g3_x3_median_alt": (caps, "median", None),
                "g3_x3_auto_alt": (caps, "auto", None),
                "g3_x3_polarity_mean_alt": (
                    caps, "polarity_mean", POLARITIES
                ),
            }
            for name, (cap_list, method, polarities) in settings.items():
                out = decode_capsule_diverse(
                    cap_list, names, cb, roles,
                    method=method, winsorize_each_sigma=4.0,
                    refine_passes=8, polarities=polarities,
                )
                acc[name].append(
                    sum(out[roles[j]][0] == truth[roles[j]]
                        for j in range(K)) / K
                )
        pol_arr = np.asarray(acc["g3_x3_polarity_mean_alt"])
        row = {
            "experiment": "polarity_auto_comparison", "block": block,
            "snr_db": snr_db, "noise_correlation": rho,
            "polarities": POLARITIES, "dim": D, "codebook": M, "K": K,
            "trials": TRIALS,
            "receivers": {
                name: {
                    "mean_top1": round(float(np.mean(vals)), 4),
                    "sd_top1": round(float(np.std(vals, ddof=1)), 4),
                    "per_trial_top1": [round(float(v), 4) for v in vals],
                }
                for name, vals in acc.items()
            },
            "polarity_mean_minus_auto_pp": round(
                100.0 * float(np.mean(
                    pol_arr - np.asarray(acc["g3_x3_auto_alt"])
                )), 2
            ),
            "polarity_mean_minus_mean_alt_pp": round(
                100.0 * float(np.mean(
                    pol_arr - np.asarray(acc["g3_x3_mean_alt"])
                )), 2
            ),
            "polarity_mean_minus_median_pp": round(
                100.0 * float(np.mean(
                    pol_arr - np.asarray(acc["g3_x3_median_alt"])
                )), 2
            ),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
