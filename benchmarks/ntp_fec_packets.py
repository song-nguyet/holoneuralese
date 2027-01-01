"""Self-describing FEC packet overhead and round-trip verification.

Measures payload bytes vs self-describing packet bytes (19 B header/CRCs
per shard packet, including original-data CRC) for systematic RS(k,m) GF(256)
shards wrapping compressed g3 NTP1 frames (d=1024, M=128, K in {16,48}),
verifies NTP round-trip under m random packet erasures for 20 patterns/config,
and also under m total losses split as (m-2) erasures + 2 CRC-detectable
corrupted packets using ``ignore_corrupt=True``. Computes exact binomial
success probabilities for independent erasures.

Owner-run synthetic measurement; not independent replication.

Output: benchmarks/ntp_fec_packets_results.jsonl
Run:    PYTHONPATH=src python benchmarks/ntp_fec_packets.py
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import (
    HolographicThoughtCapsule,
    decode_ntp_bytes,
    decode_ntp_fec_packets,
    encode_ntp_bytes,
    encode_ntp_fec_packets,
    sample_unitary_codebook,
)

OUT = os.path.join(os.path.dirname(__file__), "ntp_fec_packets_results.jsonl")
D, M, SEED = 1024, 128, 20300102
KS = (16, 48)
CONFIGS = ((8, 4), (8, 8), (16, 8), (16, 16))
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
    for k in KS:
        roles = [f"space-role-{j}" for j in range(k)]
        cap = HolographicThoughtCapsule(dim=D, namespace_seed=SEED)
        for j in range(k):
            cap.write_branch(roles[j], cb[j])
        frame_bytes = len(encode_ntp_bytes(cap, bits="g3", compress=True))
        expected, _ = decode_ntp_bytes(
            encode_ntp_bytes(cap, bits="g3", compress=True)
        )
        for data_shards, parity_shards in CONFIGS:
            shard_size = (frame_bytes + data_shards - 1) // data_shards
            packets = encode_ntp_fec_packets(
                cap, data_shards, parity_shards,
                bits="g3", compress=True, shard_size=shard_size,
            )
            n = data_shards + parity_shards
            rng = np.random.default_rng(
                8000 + 13 * k + 101 * data_shards + 7 * parity_shards
            )
            verified = 0
            for _ in range(20):
                erased = set(rng.choice(n, parity_shards, replace=False).tolist())
                kept = [p for i, p in enumerate(packets) if i not in erased]
                decoded, meta = decode_ntp_fec_packets(kept)
                if (
                    np.allclose(decoded.psi, expected.psi)
                    and decoded.manifest_roles == expected.manifest_roles
                    and meta["q"] == "g3"
                ):
                    verified += 1
            # Mixed loss: (m - 2) erased packets + 2 corrupted packets whose
            # per-packet CRC fails, skipped via ignore_corrupt=True.
            n_corrupt = min(2, parity_shards)
            n_erased = parity_shards - n_corrupt
            corrupt_rng = np.random.default_rng(
                9000 + 17 * k + 103 * data_shards + 11 * parity_shards
            )
            corrupt_verified = 0
            for _ in range(20):
                order = corrupt_rng.permutation(n)
                erased = set(order[:n_erased].tolist())
                corrupt_idx = order[n_erased:n_erased + n_corrupt].tolist()
                received = [
                    p for i, p in enumerate(packets)
                    if i not in erased and i not in corrupt_idx
                ]
                for i in corrupt_idx:
                    bad = bytearray(packets[i])
                    # Flip a payload/shard byte so the per-packet CRC fails.
                    pos = 15 + (i * 7) % (len(bad) - 19)
                    bad[pos] ^= 0x01
                    received.append(bytes(bad))
                decoded, meta = decode_ntp_fec_packets(
                    received, ignore_corrupt=True
                )
                if (
                    np.allclose(decoded.psi, expected.psi)
                    and decoded.manifest_roles == expected.manifest_roles
                    and meta["q"] == "g3"
                ):
                    corrupt_verified += 1
            payload_bytes = n * shard_size
            packet_bytes = sum(len(p) for p in packets)
            row = {
                "experiment": "ntp_fec_packets", "dim": D, "codebook": M,
                "K": k, "frame_bytes": frame_bytes,
                "config": f"rs_{data_shards}_{parity_shards}",
                "data_shards": data_shards,
                "parity_shards": parity_shards,
                "shard_size": shard_size,
                "payload_bytes": payload_bytes,
                "packet_bytes": packet_bytes,
                "framing_overhead_bytes": packet_bytes - payload_bytes,
                "packet_payload_ratio": round(packet_bytes / payload_bytes, 4),
                "packet_vs_repetition2": round(
                    packet_bytes / (2 * frame_bytes), 4
                ),
                "packet_vs_repetition3": round(
                    packet_bytes / (3 * frame_bytes), 4
                ),
                "transmission_slots": n,
                "erasure_tolerance": parity_shards,
                "success_probability": {
                    f"{p:.2f}": round(survival(n, data_shards, p), 5)
                    for p in P_RATES
                },
                "roundtrip_verified": verified == 20,
                "patterns_verified": verified,
                "erased_packets_mixed_pattern": n_erased,
                "corrupt_packets_mixed_pattern": n_corrupt,
                "ignore_corrupt_verified": corrupt_verified == 20,
                "ignore_corrupt_patterns_verified": corrupt_verified,
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
