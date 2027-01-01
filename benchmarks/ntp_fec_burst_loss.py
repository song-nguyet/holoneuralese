"""Burst-correlated packet-loss benchmark for individual NTF1 vs grouped NTG1 FEC.

Compares systematic RS(k,m) packets under a two-state Gilbert-Elliott packet
loss process (good state loss=0, bad state loss=1, mean bad-state fraction p,
mean bad-run length L packets) against the independent-packet binomial
baseline. Grouping G shards per packet lowers framing bytes but one lost
grouped packet erases up to G shards, so burst loss can penalize larger G.

Owner-run synthetic simulation at d=1024, M=128, compressed g3 frames,
K in {16, 48}, configs rs_8_8/rs_16_16, G in {1,2,4,8}, p in {0.1,0.2},
L in {1,4,8}, 5000 trials/cell. Not RF/network trace data.

Output: benchmarks/ntp_fec_burst_loss_results.jsonl
Run:    PYTHONPATH=src python benchmarks/ntp_fec_burst_loss.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import (
    HolographicThoughtCapsule,
    encode_ntp_bytes,
    encode_ntp_fec_shards,
    erasure_recovery_probability,
    sample_unitary_codebook,
)

OUT = os.path.join(os.path.dirname(__file__), "ntp_fec_burst_loss_results.jsonl")
D, M, SEED = 1024, 128, 20300102
KS = (16, 48)
CONFIGS = ((8, 8), (16, 16))
GROUP_SIZES = (1, 2, 4, 8)
P_RATES = (0.10, 0.20)
BURST_LENGTHS = (1, 4, 8)
TRIALS = 5000


def simulate_burst_loss(rng, packets, tolerance, mean_loss, burst_len):
    """Return success fraction under a two-state Markov packet-loss process."""
    b = 1.0 / float(burst_len)
    a = (mean_loss * b) / (1.0 - mean_loss)
    state = rng.random(TRIALS) < mean_loss  # stationary initial state
    lost = state.astype(np.int16)
    for _ in range(1, packets):
        draw = rng.random(TRIALS)
        state = np.where(state, draw >= b, draw < a)
        lost += state.astype(np.int16)
    return float(np.mean(lost <= tolerance))


def main():
    names = [f"space-concept-{i}" for i in range(M)]
    _, cb = sample_unitary_codebook(names, D, SEED)
    rows = []
    for k_roles in KS:
        roles = [f"space-role-{j}" for j in range(k_roles)]
        cap = HolographicThoughtCapsule(dim=D, namespace_seed=SEED)
        for j in range(k_roles):
            cap.write_branch(roles[j], cb[j])
        frame = encode_ntp_bytes(cap, bits="g3", compress=True)
        for k, m in CONFIGS:
            shards = encode_ntp_fec_shards(
                cap, k, m, bits="g3", compress=True
            )
            for g in GROUP_SIZES:
                if k % g or m % g:
                    continue
                packets = (
                    shards.packetize()
                    if g == 1
                    else shards.packetize_grouped(g)
                )
                total_packets = len(packets)
                tolerance = m // g
                packet_bytes = sum(map(len, packets))
                for p in P_RATES:
                    independent = erasure_recovery_probability(
                        k // g, m // g, p
                    )
                    for burst_len in BURST_LENGTHS:
                        seed = (
                            SEED + 30000 + 131 * k_roles + 17 * k
                            + 7 * m + 53 * g + 1009 * int(p * 100)
                            + 13 * burst_len
                        )
                        rng = np.random.default_rng(seed)
                        burst_prob = simulate_burst_loss(
                            rng, total_packets, tolerance, p, burst_len
                        )
                        row = {
                            "experiment": "ntp_fec_burst_loss",
                            "dim": D, "codebook": M, "K": k_roles,
                            "frame_bytes": len(frame),
                            "config": f"rs_{k}_{m}",
                            "data_shards": k, "parity_shards": m,
                            "group_size": g,
                            "total_packets": total_packets,
                            "erasure_tolerance_packets": tolerance,
                            "packet_bytes": packet_bytes,
                            "mean_packet_loss": p,
                            "mean_burst_length_packets": burst_len,
                            "trials": TRIALS,
                            "independent_success_probability": round(
                                independent, 5
                            ),
                            "burst_success_probability": round(
                                burst_prob, 5
                            ),
                            "burst_vs_independent_pp": round(
                                100.0 * (burst_prob - independent), 2
                            ),
                        }
                        rows.append(row)
                        print(json.dumps(row), flush=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
