"""Grouped NTG1 FEC packets: framing overhead and packet-loss tradeoff.

Compares individual NTF1 packets (19 B overhead/shard) with grouped NTG1
packets carrying G contiguous shards (20 B overhead/packet, amortized
20/G B/shard) for systematic RS(k,m) shards wrapping compressed g3 NTP1
frames at d=1024, M=128, K in {16, 48}. Grouped packet loss erases all G
shards in that packet, so erasure tolerance is counted in whole packets
(floor(m/G) when G divides k and m) and success probability uses an
independent per-packet erasure model with n/G packets and k/G data packets.

Owner-run synthetic measurement; not independent replication.

Output: benchmarks/ntp_fec_grouped_results.jsonl
Run:    PYTHONPATH=src python benchmarks/ntp_fec_grouped.py
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import (
    HolographicThoughtCapsule,
    decode_fec_packets,
    decode_ntp_bytes,
    encode_ntp_bytes,
    encode_ntp_fec_shards,
    sample_unitary_codebook,
)

OUT = os.path.join(os.path.dirname(__file__), "ntp_fec_grouped_results.jsonl")
D, M, SEED = 1024, 128, 20300102
KS = (16, 48)
CONFIGS = ((8, 8), (16, 16))
GROUP_SIZES = (2, 4, 8)
P_RATES = (0.10, 0.20, 0.30, 0.40)


def survival(n, k, p):
    return sum(
        math.comb(n, j) * (p ** (n - j)) * ((1.0 - p) ** j)
        for j in range(k, n + 1)
    )


def main():
    names = [f"space-concept-{i}" for i in range(M)]
    _, cb = sample_unitary_codebook(names, D, SEED)
    rows = []
    for k_roles in KS:
        roles = [f"space-role-{j}" for j in range(k_roles)]
        cap = HolographicThoughtCapsule(dim=D, namespace_seed=SEED)
        for j in range(k_roles):
            cap.write_branch(roles[j], cb[j])
        frame_bytes = len(encode_ntp_bytes(cap, bits="g3", compress=True))
        expected, _ = decode_ntp_bytes(
            encode_ntp_bytes(cap, bits="g3", compress=True)
        )
        for k, m in CONFIGS:
            shard_size = (frame_bytes + k - 1) // k
            shards = encode_ntp_fec_shards(
                cap, k, m, bits="g3", compress=True, shard_size=shard_size
            )
            ntf1 = shards.packetize()
            ntf1_bytes = sum(map(len, ntf1))
            payload_bytes = (k + m) * shard_size
            for g in GROUP_SIZES:
                if k % g or m % g:
                    continue
                grouped = shards.packetize_grouped(g)
                total_packets = len(grouped)
                data_packets = k // g
                tolerated_packets = m // g
                packet_bytes = sum(map(len, grouped))
                rng = np.random.default_rng(
                    12000 + 19 * k_roles + 97 * k + 7 * m + 3 * g
                )
                verified = 0
                for _ in range(20):
                    erased = set(
                        rng.choice(total_packets, tolerated_packets, replace=False)
                        .tolist()
                    )
                    kept = [p for i, p in enumerate(grouped) if i not in erased]
                    try:
                        frame = decode_fec_packets(kept)
                        decoded, meta = decode_ntp_bytes(frame)
                    except ValueError:
                        continue
                    if (
                        np.allclose(decoded.psi, expected.psi)
                        and decoded.manifest_roles == expected.manifest_roles
                        and meta["q"] == "g3"
                    ):
                        verified += 1
                row = {
                    "experiment": "ntp_fec_grouped", "dim": D, "codebook": M,
                    "K": k_roles, "frame_bytes": frame_bytes,
                    "config": f"rs_{k}_{m}", "data_shards": k,
                    "parity_shards": m, "shard_size": shard_size,
                    "shards_per_packet": g,
                    "total_shards": k + m,
                    "total_packets": total_packets,
                    "data_packets": data_packets,
                    "erasure_tolerance_packets": tolerated_packets,
                    "erasure_tolerance_shards": m,
                    "payload_bytes": payload_bytes,
                    "ntf1_packet_bytes": ntf1_bytes,
                    "packet_bytes": packet_bytes,
                    "framing_overhead_bytes": packet_bytes - payload_bytes,
                    "overhead_per_shard_bytes": round(
                        (packet_bytes - payload_bytes) / (k + m), 3
                    ),
                    "packet_vs_ntf1": round(packet_bytes / ntf1_bytes, 4),
                    "packet_vs_repetition3": round(
                        packet_bytes / (3 * frame_bytes), 4
                    ),
                    "packet_vs_repetition2": round(
                        packet_bytes / (2 * frame_bytes), 4
                    ),
                    "packet_loss_success_probability": {
                        f"{p:.2f}": round(
                            survival(total_packets, data_packets, p), 5
                        )
                        for p in P_RATES
                    },
                    "roundtrip_verified": verified == 20,
                    "patterns_verified": verified,
                }
                rows.append(row)
                print(json.dumps(row), flush=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
