"""Alternating-polarity g3 diversity against common-mode channel noise.

Follow-up to the g3 diversity envelope failure mode: when copy noise is highly
correlated (rho -> 1) or a coherent burst hits every copy identically, plain
mean/median repetition diversity loses its gain. Encoding odd-indexed copies
with negated vector and metadata ``"pol": -1`` lets the decoder apply the
recorded sign back so decoded capsules align to the original vector while a
common additive noise component changes sign between copies. Averaging an
even number of alternating copies cancels the common component exactly
(odd counts leave a 1/copies residual).

Synthetic owner-run simulation, d=1024 M=128 K=48, 15 trials/cell, refine8,
per-copy 4-sigma winsorization. Not RF/channel-trace data and not independent
replication.

Output: benchmarks/polarity_diversity_results.jsonl
Run:    PYTHONPATH=src python benchmarks/polarity_diversity.py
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
    encode_diversity_frames,
    encode_ntp_bytes,
    sample_unitary_codebook,
)
from holoneuralese.unitary_hrr import deterministic_role_vector

OUT = os.path.join(os.path.dirname(__file__), "polarity_diversity_results.jsonl")
SEED = 20300102
D, M, K = 1024, 128, 48
TRIALS = 15


def burst_vector(rng, length, amp, rms, offset=None, sign=None):
    vec = np.zeros(D, dtype=np.float64)
    start = int(rng.integers(D - length + 1)) if offset is None else offset
    if sign is None:
        sign = 1.0 if rng.random() < 0.5 else -1.0
    vec[start:start + length] = sign * amp * rms
    return vec


def make_received(psi, roles):
    cap = HolographicThoughtCapsule(dim=D, namespace_seed=SEED)
    cap.psi = psi
    cap.manifest_roles = list(roles)
    return cap


def main():
    names = [f"space-concept-{i}" for i in range(M)]
    _, cb = sample_unitary_codebook(names, D, SEED)
    roles = [f"space-role-{j}" for j in range(K)]
    cells = []
    for rho in (0.0, 0.5, 0.9, 1.0):
        cells.append(("awgn_correlation", {"snr_db": 0.0,
                                           "noise_correlation": rho}))
    for rho in (0.9, 1.0):
        cells.append(("awgn_correlation", {"snr_db": -6.0,
                                           "noise_correlation": rho}))
    for overlap in (0.5, 1.0):
        cells.append(("burst_overlap", {"burst_length": 64,
                                        "amplitude_x_rms": 12.0,
                                        "overlap_fraction": overlap}))
    # Negative control: copies 0 and 1 carry anti-correlated noise (n, -n).
    # Plain averaging cancels it; alternating polarity reinforces it.
    cells.append(("anti_correlated_pair", {"snr_db": 0.0}))

    rows = []
    receiver_names = (
        "f16_x1", "g3_x1", "g3_x2_mean", "g3_x2_mean_alt",
        "g3_x3_median", "g3_x3_mean_alt",
    )
    for cell_index, (block, params) in enumerate(cells):
        acc = {name: [] for name in receiver_names}
        frame_bytes = {"pos": [], "neg": []}
        for trial in range(TRIALS):
            rng = np.random.default_rng(SEED + 20011 * cell_index + 103 * trial)
            ids = rng.choice(M, K, replace=False)
            x = sum(
                (bind(deterministic_role_vector(roles[j], D, SEED),
                      cb[int(ids[j])]) for j in range(K)),
                np.zeros(D),
            )
            source = HolographicThoughtCapsule(dim=D, namespace_seed=SEED)
            source.psi = x
            source.manifest_roles = list(roles)
            f16_tx, _ = decode_ntp_bytes(encode_ntp_bytes(source))
            g3_tx, _ = decode_ntp_bytes(encode_ntp_bytes(source, bits="g3"))
            truth = {roles[j]: names[int(ids[j])] for j in range(K)}

            pos_frame = encode_ntp_bytes(source, bits="g3", compress=True)
            neg_frame = encode_ntp_bytes(
                source, bits="g3", compress=True, polarity=-1
            )
            frame_bytes["pos"].append(len(pos_frame))
            frame_bytes["neg"].append(len(neg_frame))
            # The negative frame must decode back to the same aligned vector,
            # and encode_diversity_frames must alternate polarity frames.
            neg_dec, neg_meta = decode_ntp_bytes(neg_frame)
            np.testing.assert_allclose(neg_dec.psi, g3_tx.psi, atol=0.0)
            assert neg_meta["pol"] == -1
            alt_frames = encode_diversity_frames(
                source, copies=3, bits="g3", compress=True,
                alternate_polarity=True,
            )
            assert alt_frames[0] == pos_frame and alt_frames[1] == neg_frame
            assert alt_frames[2] == pos_frame

            rms = np.linalg.norm(g3_tx.psi) / np.sqrt(D)
            if block == "awgn_correlation":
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
                f16_recv = make_received(
                    f16_tx.psi + rng.normal(0.0, sigma, D), roles
                )
            elif block == "anti_correlated_pair":
                sigma = rms / (10.0 ** (params["snr_db"] / 20.0))
                n = rng.normal(0.0, 1.0, D) * sigma
                noises = [n, -n.copy(), n.copy()]
                f16_recv = make_received(
                    f16_tx.psi + rng.normal(0.0, sigma, D), roles
                )
            else:
                length = params["burst_length"]
                amp = params["amplitude_x_rms"]
                start = int(rng.integers(D - length + 1))
                sign = 1.0 if rng.random() < 0.5 else -1.0
                full = burst_vector(rng, length, amp, rms,
                                    offset=start, sign=sign)
                half_len = max(1, length // 2)
                half = burst_vector(rng, half_len, amp, rms,
                                    offset=start, sign=sign)
                overlap = params["overlap_fraction"]
                if overlap == 0.0:
                    noises = [
                        burst_vector(rng, length, amp, rms) for _ in range(3)
                    ]
                elif overlap == 0.5:
                    noises = [full, half, half]
                else:
                    noises = [full, full, full]
                f16_recv = make_received(
                    f16_tx.psi + burst_vector(rng, length, amp, rms), roles
                )

            base_caps = [
                make_received(g3_tx.psi + noise, roles) for noise in noises
            ]
            alt_caps = [
                make_received(
                    g3_tx.psi + (1.0 if i % 2 == 0 else -1.0) * noises[i],
                    roles,
                )
                for i in range(3)
            ]
            receivers = {
                "f16_x1": ([f16_recv], "mean"),
                "g3_x1": ([base_caps[0]], "mean"),
                "g3_x2_mean": (base_caps[:2], "mean"),
                "g3_x2_mean_alt": (alt_caps[:2], "mean"),
                "g3_x3_median": (base_caps, "median"),
                "g3_x3_mean_alt": (alt_caps, "mean"),
            }
            for receiver, (caps, method) in receivers.items():
                out = decode_capsule_diverse(
                    caps, names, cb, roles,
                    method=method, winsorize_each_sigma=4.0,
                    refine_passes=8,
                )
                acc[receiver].append(
                    sum(out[roles[j]][0] == truth[roles[j]]
                        for j in range(K)) / K
                )

        def mean(vals):
            return float(np.mean(vals))

        row = {
            "experiment": "polarity_diversity", "block": block, **params,
            "dim": D, "codebook": M, "K": K, "trials": TRIALS,
            "g3_pos_zlib_bytes_mean": round(mean(frame_bytes["pos"]), 2),
            "g3_neg_pol_zlib_bytes_mean": round(mean(frame_bytes["neg"]), 2),
            "receivers": {
                name: {
                    "mean_top1": round(mean(vals), 4),
                    "sd_top1": round(float(np.std(vals, ddof=1)), 4),
                    "per_trial_top1": [round(float(v), 4) for v in vals],
                }
                for name, vals in acc.items()
            },
            "paired_alt_x2_minus_base_x2_pp": round(
                100.0 * mean(np.asarray(acc["g3_x2_mean_alt"])
                             - np.asarray(acc["g3_x2_mean"])), 2
            ),
            "paired_alt_x2_minus_f16_pp": round(
                100.0 * mean(np.asarray(acc["g3_x2_mean_alt"])
                             - np.asarray(acc["f16_x1"])), 2
            ),
            "paired_alt_x3mean_minus_base_x2_pp": round(
                100.0 * mean(np.asarray(acc["g3_x3_mean_alt"])
                             - np.asarray(acc["g3_x2_mean"])), 2
            ),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
