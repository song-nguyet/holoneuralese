"""Operating envelope and failure modes of the g3 diversity receiver.

Follow-up stress test for the flagship g3 repetition-diversity result
(benchmarks/g3_diversity_receiver.py), at d=1024 M=128 K=48, 15 trials/cell:

A. Burst-length sweep at amplitude 12x RMS, lengths L in
   {1,4,16,32,64,128,256}, independent bursts per copy.
B. Burst-amplitude sweep at L=64, amplitudes in {2,4,8,12,20,40}x RMS.
C. Correlated AWGN at SNR 0 dB: copy noise correlation rho in
   {0,0.5,0.9,1.0} (common component sqrt(rho), independent sqrt(1-rho)).
D. Correlated/overlapping 64-sample bursts: copy 2/3 share 0%, 50%, or 100%
   of copy 1's burst interval/sign pattern (coherent overlap).

Receivers (per-copy 4-sigma winsorization, refine_passes=8):
- f16_x1, g3_x1, g3_x2_mean, g3_x3_median (same conventions as the flagship
  benchmark; repeated-frame wire sizes unchanged).

All results are synthetic owner-run on one Android/Termux VM, not
independent replication and not real RF/channel-trace data.

Output: benchmarks/g3_diversity_envelope_results.jsonl
Run:    PYTHONPATH=src python benchmarks/g3_diversity_envelope.py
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

OUT = os.path.join(os.path.dirname(__file__), "g3_diversity_envelope_results.jsonl")
SEED = 20300102
D, M, K = 1024, 128, 48
TRIALS = 15


def burst(rng, psi, length, amp):
    y = psi.copy()
    rms = np.linalg.norm(psi) / np.sqrt(D)
    start = int(rng.integers(D - length + 1))
    sign = 1.0 if rng.random() < 0.5 else -1.0
    y[start:start + length] += sign * amp * rms
    return y


def make_received(psi, roles):
    cap = HolographicThoughtCapsule(dim=D, namespace_seed=SEED)
    cap.psi = psi
    cap.manifest_roles = list(roles)
    return cap


def decode_receivers(copies, names, cb, roles):
    # copies: dict receiver -> (list_of_capsules, method)
    out = {}
    for receiver, (caps, method) in copies.items():
        res = decode_capsule_diverse(
            caps, names, cb, roles,
            method=method, winsorize_each_sigma=4.0, refine_passes=8,
        )
        out[receiver] = res
    return out


def main():
    names = [f"space-concept-{i}" for i in range(M)]
    _, cb = sample_unitary_codebook(names, D, SEED)
    roles = [f"space-role-{j}" for j in range(K)]
    rows = []
    block_cells = []
    for length in (1, 4, 16, 32, 64, 128, 256):
        block_cells.append(("burst_length", {"burst_length": length,
                                             "amplitude_x_rms": 12.0}))
    for amp in (2.0, 4.0, 8.0, 12.0, 20.0, 40.0):
        block_cells.append(("burst_amplitude", {"burst_length": 64,
                                                "amplitude_x_rms": amp}))
    for rho in (0.0, 0.5, 0.9, 1.0):
        block_cells.append(("awgn_correlation", {"snr_db": 0.0,
                                                 "noise_correlation": rho}))
    for overlap in (0.0, 0.5, 1.0):
        block_cells.append(("burst_overlap", {"burst_length": 64,
                                              "amplitude_x_rms": 12.0,
                                              "overlap_fraction": overlap}))

    cell_index = 0
    for block, params in block_cells:
        acc = {r: [] for r in ("f16_x1", "g3_x1", "g3_x2_mean", "g3_x3_median")}
        for trial in range(TRIALS):
            rng = np.random.default_rng(
                SEED + 10007 * cell_index + 101 * trial
            )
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

            if block == "awgn_correlation":
                rms = np.linalg.norm(g3_tx.psi) / np.sqrt(D)
                rho = params["noise_correlation"]
                common = rng.normal(0.0, 1.0, D)
                noises = []
                for _ in range(3):
                    ind = rng.normal(0.0, 1.0, D)
                    noise = rms * (
                        np.sqrt(rho) * common
                        + np.sqrt(max(0.0, 1.0 - rho)) * ind
                    )
                    noises.append(g3_tx.psi + noise)
                f16_recv = make_received(
                    f16_tx.psi + rng.normal(0.0, rms, D), roles
                )
                g3_received = [make_received(y, roles) for y in noises]
            elif block == "burst_overlap":
                length = params["burst_length"]
                amp = params["amplitude_x_rms"]
                rms_g = np.linalg.norm(g3_tx.psi) / np.sqrt(D)
                start = int(rng.integers(D - length + 1))
                sign = 1.0 if rng.random() < 0.5 else -1.0
                base = g3_tx.psi.copy()
                base[start:start + length] += sign * amp * rms_g
                overlap = params["overlap_fraction"]
                copies = [base]
                for _ in range(2):
                    if overlap == 0.0:
                        copies.append(burst(rng, g3_tx.psi, length, amp))
                    elif overlap == 0.5:
                        y = g3_tx.psi.copy()
                        half = max(1, length // 2)
                        y[start:start + half] += sign * amp * rms_g
                        copies.append(y)
                    else:
                        copies.append(base.copy())
                f16_recv = make_received(
                    burst(rng, f16_tx.psi, length, amp), roles
                )
                g3_received = [make_received(y, roles) for y in copies]
            else:
                length = params["burst_length"]
                amp = params["amplitude_x_rms"]
                f16_recv = make_received(
                    burst(rng, f16_tx.psi, length, amp), roles
                )
                g3_received = [
                    make_received(burst(rng, g3_tx.psi, length, amp), roles)
                    for _ in range(3)
                ]

            receivers = {
                "f16_x1": ([f16_recv], "mean"),
                "g3_x1": ([g3_received[0]], "mean"),
                "g3_x2_mean": (g3_received[:2], "mean"),
                "g3_x3_median": (g3_received, "median"),
            }
            decoded = decode_receivers(receivers, names, cb, roles)
            for name, out in decoded.items():
                acc[name].append(
                    sum(out[roles[j]][0] == truth[roles[j]] for j in range(K)) / K
                )
        cell_index += 1
        row = {
            "experiment": "g3_diversity_envelope", "block": block,
            **params, "dim": D, "codebook": M, "K": K, "trials": TRIALS,
            "receivers": {
                name: {
                    "mean_top1": round(float(np.mean(vals)), 4),
                    "sd_top1": round(float(np.std(vals, ddof=1)), 4),
                    "per_trial_top1": [round(float(v), 4) for v in vals],
                }
                for name, vals in acc.items()
            },
            "paired_g3x2_minus_f16_pp": round(
                100.0 * float(np.mean(np.asarray(acc["g3_x2_mean"])
                                      - np.asarray(acc["f16_x1"]))), 2
            ),
            "paired_g3x3margin_minus_f16_pp": round(
                100.0 * float(np.mean(np.asarray(acc["g3_x3_median"])
                                      - np.asarray(acc["f16_x1"]))), 2
            ),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
