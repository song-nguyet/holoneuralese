"""Flagship repetition-diversity receiver for low-bit g3 capsules.

Sends a g3-quantized capsule over r independent channel uses, winsorizes each
received copy, combines copies coordinate-wise (mean or median), and decodes
with 8-pass joint refinement. Compares against a single f16/g3 transmission on
bytes, transmission count, and branch Top-1 across synthetic channels.

Protocol (owner-run synthetic, fixed seeds):
- d=1024, M=128 unit-unitary codebook (seed 20300102), K in {16, 48},
  equal unit branch weights, serialized through raw NTP1 f16 or g3 frames
  and decoded back before the channel is applied (source quantization is
  included in the transmitted vector).
- Scenarios: clean, AWGN 0/-6/-10 dB, cosmic impulse, 16-sample burst,
  64-sample burst, 20% block fade; 20 trials/cell.
- Receivers:
    f16_x1          one f16 frame, 4-sigma MAD clip, refine8
    g3_x1           one g3 frame, 4-sigma MAD clip, refine8
    g3_x2_mean      two independent g3 frames, per-copy 4-sigma MAD clip,
                    coordinate-wise mean, refine8
    g3_x3_mean      three independent g3 frames, per-copy clip, mean, refine8
    g3_x3_median    three independent g3 frames, per-copy clip, median, refine8
- Wire bytes for r copies are r times the complete raw frame size (metadata
  repeated in every frame, so no hidden header compression). Each copy also
  costs a separate channel use/latency slot; r>1 is repetition diversity and
  assumes independent channel realizations (correlated errors negate diversity).

All numbers are synthetic owner-run measurements on one Android/Termux VM;
not independent replication, not RF/channel qualification.

Output: benchmarks/g3_diversity_receiver_results.jsonl
Run:    PYTHONPATH=src python benchmarks/g3_diversity_receiver.py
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

OUT = os.path.join(os.path.dirname(__file__), "g3_diversity_receiver_results.jsonl")
SEED = 20300102
D, M = 1024, 128
KS = (16, 48)
TRIALS = 20
SCENARIOS = (
    "clean", "awgn0db", "awgn-6db", "awgn-10db",
    "cosmic_impulse", "16sample_burst", "64sample_burst",
    "20pct_block_fade",
)


def apply_channel(rng, x, scenario):
    y = x.copy()
    rms = np.linalg.norm(x) / np.sqrt(D)
    if scenario.startswith("awgn"):
        snr = float(scenario[4:].replace("db", ""))
        y += rng.normal(0.0, rms * 10 ** (-snr / 20.0), D)
    elif scenario == "cosmic_impulse":
        ix = rng.choice(D, int(rng.integers(1, 5)), replace=False)
        y[ix] += rng.choice([-1.0, 1.0], len(ix)) * 30.0 * rms
    elif scenario == "16sample_burst":
        i = int(rng.integers(D - 16))
        y[i:i + 16] += rng.choice([-1.0, 1.0]) * 12.0 * rms
    elif scenario == "64sample_burst":
        i = int(rng.integers(D - 64))
        y[i:i + 64] += rng.choice([-1.0, 1.0]) * 12.0 * rms
    elif scenario == "20pct_block_fade":
        ix = rng.choice(D, D // 5, replace=False)
        y[ix] *= 0.1
    return y


def make_received(psi, roles, seed):
    cap = HolographicThoughtCapsule(dim=D, namespace_seed=seed)
    cap.psi = psi
    cap.manifest_roles = list(roles)
    return cap


def bootstrap_ci(values, seed, n_boot=2000):
    arr = np.asarray(values, dtype=float)
    if arr.size < 2:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    return [round(float(np.percentile(means, 2.5)), 4),
            round(float(np.percentile(means, 97.5)), 4)]


def main():
    names = [f"space-concept-{i}" for i in range(M)]
    _, cb = sample_unitary_codebook(names, D, SEED)
    rows = []
    for k_idx, k in enumerate(KS):
        roles = [f"space-role-{j}" for j in range(k)]
        # Wire-size reference using a fixed representative capsule.
        ref = HolographicThoughtCapsule(dim=D, namespace_seed=SEED)
        for j in range(k):
            ref.write_branch(roles[j], cb[j])
        f16_bytes = len(encode_ntp_bytes(ref))
        g3_bytes = len(encode_ntp_bytes(ref, bits="g3"))
        for s_idx, scenario in enumerate(SCENARIOS):
            receiver_acc = {
                "f16_x1": [], "g3_x1": [], "g3_x2_mean": [],
                "g3_x3_mean": [], "g3_x3_median": [],
            }
            for trial in range(TRIALS):
                rng = np.random.default_rng(
                    SEED + 100003 * s_idx + 7919 * k_idx + 97 * trial
                )
                ids = rng.choice(M, k, replace=False)
                x = sum(
                    (bind(deterministic_role_vector(roles[j], D, SEED),
                          cb[int(ids[j])]) for j in range(k)),
                    np.zeros(D),
                )
                source = HolographicThoughtCapsule(dim=D, namespace_seed=SEED)
                source.psi = x
                source.manifest_roles = list(roles)
                f16_tx, _ = decode_ntp_bytes(encode_ntp_bytes(source))
                g3_tx, _ = decode_ntp_bytes(encode_ntp_bytes(source, bits="g3"))
                f16_recv = make_received(
                    apply_channel(rng, f16_tx.psi, scenario), roles, SEED
                )
                g3_recv = [
                    make_received(
                        apply_channel(rng, g3_tx.psi, scenario), roles, SEED
                    )
                    for _ in range(3)
                ]
                receivers = {
                    "f16_x1": ([f16_recv], "mean"),
                    "g3_x1": ([g3_recv[0]], "mean"),
                    "g3_x2_mean": (g3_recv[:2], "mean"),
                    "g3_x3_mean": (g3_recv, "mean"),
                    "g3_x3_median": (g3_recv, "median"),
                }
                for name, (copies, method) in receivers.items():
                    out = decode_capsule_diverse(
                        copies, names, cb, roles,
                        method=method, winsorize_each_sigma=4.0,
                        refine_passes=8,
                    )
                    receiver_acc[name].append(
                        sum(out[roles[j]][0] == names[int(ids[j])]
                            for j in range(k)) / k
                    )
            metadata = {
                "f16_x1": ("f16", 1, "mean", f16_bytes),
                "g3_x1": ("g3", 1, "mean", g3_bytes),
                "g3_x2_mean": ("g3", 2, "mean", 2 * g3_bytes),
                "g3_x3_mean": ("g3", 3, "mean", 3 * g3_bytes),
                "g3_x3_median": ("g3", 3, "median", 3 * g3_bytes),
            }
            for r_idx, (name, values) in enumerate(receiver_acc.items()):
                precision, copies, method, wire_bytes = metadata[name]
                arr = np.asarray(values, dtype=float)
                rows.append({
                    "experiment": "g3_diversity_receiver",
                    "dim": D, "codebook": M, "K": k,
                    "scenario": scenario, "receiver": name,
                    "precision": precision, "copies": copies,
                    "combine_method": method,
                    "frame_bytes_per_copy": f16_bytes if precision == "f16" else g3_bytes,
                    "wire_bytes": wire_bytes,
                    "wire_bytes_ratio_vs_f16": round(wire_bytes / f16_bytes, 4),
                    "total_bits_per_coord": 16 if precision == "f16" else 3 * copies,
                    "trials": TRIALS,
                    "mean_top1": round(float(arr.mean()), 4),
                    "sd_top1": round(float(arr.std(ddof=1)), 4),
                    "ci95_boot": bootstrap_ci(
                        arr, SEED + 31 * s_idx + 7 * k_idx + r_idx
                    ),
                    "per_trial_top1": [round(float(v), 4) for v in values],
                })
            print(json.dumps({
                "K": k, "scenario": scenario,
                **{n: round(float(np.mean(v)), 4)
                   for n, v in receiver_acc.items()},
                "wire_bytes": {
                    "f16_x1": f16_bytes, "g3_x1": g3_bytes,
                    "g3_x2": 2 * g3_bytes, "g3_x3": 3 * g3_bytes,
                },
            }), flush=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
