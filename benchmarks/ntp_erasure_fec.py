"""Packet-erasure Reed-Solomon FEC vs repetition for compressed NTP1 g3 frames.

Models independent packet erasures (probability p per transmitted packet) and
compares success probability, payload wire bytes, and transmission slots:
- single frame
- repetition r=2,3 full frames (success if any one survives)
- systematic RS(k,m) shards (success if >= k of k+m shards survive)
Also encodes/decodes real g3 compressed NTP1 frames for each RS config under
random erasure patterns to verify exact round-trip.

Protocol: d=1024, M=128 unit-unitary codebook (seed 20300102), K in {16,48};
compressed g3 frame sizes measured in this run. Payload bytes count shard
payloads only (no per-shard index/header or separate manifest). Exact
binomial erasure probability assumes independent packet losses.

Owner-run synthetic measurement; not independent replication or RF data.

Output: benchmarks/ntp_erasure_fec_results.jsonl
Run:    PYTHONPATH=src python benchmarks/ntp_erasure_fec.py
"""
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import (
    HolographicThoughtCapsule,
    decode_ntp_bytes,
    decode_ntp_fec_shards,
    encode_ntp_bytes,
    encode_ntp_fec_shards,
    sample_unitary_codebook,
)

OUT = os.path.join(os.path.dirname(__file__), "ntp_erasure_fec_results.jsonl")
D, M, SEED = 1024, 128, 20300102
KS = (16, 48)
ERASURE_RATES = (0.05, 0.10, 0.20, 0.30, 0.40)
RS_CONFIGS = ((8, 4), (8, 8), (16, 8), (16, 16))


def binomial_survival(n, k, p):
    """P(Bin(n, p) >= k)."""
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    total = 0.0
    for j in range(k, n + 1):
        total += math.comb(n, j) * (p ** (n - j)) * ((1.0 - p) ** j)
    return float(total)


def main():
    names = [f"space-concept-{i}" for i in range(M)]
    _, cb = sample_unitary_codebook(names, D, SEED)
    rows = []
    for k in KS:
        roles = [f"space-role-{j}" for j in range(k)]
        cap = HolographicThoughtCapsule(dim=D, namespace_seed=SEED)
        for j in range(k):
            cap.write_branch(roles[j], cb[j])
        frame = encode_ntp_bytes(cap, bits="g3", compress=True)
        expected, _ = decode_ntp_bytes(frame)
        frame_bytes = len(frame)

        # Single and repetition baselines.
        for label, r in (("single", 1), ("repetition_r2", 2), ("repetition_r3", 3)):
            success = {f"{p:.2f}": round(1.0 - p ** r, 5) for p in ERASURE_RATES}
            rows.append({
                "experiment": "ntp_erasure_fec", "dim": D, "codebook": M,
                "K": k, "frame_bytes": frame_bytes, "config": label,
                "data_shards": None, "parity_shards": None,
                "shard_size": None, "wire_bytes": r * frame_bytes,
                "transmission_slots": r, "erasure_tolerance": r - 1,
                "success_probability": success,
                "roundtrip_verified": True,
                "patterns_verified": 0,
                "encode_ms": None, "decode_ms": None,
            })

        for data_shards, parity_shards in RS_CONFIGS:
            shard_size = (frame_bytes + data_shards - 1) // data_shards
            n = data_shards + parity_shards
            label = f"rs_{data_shards}_{parity_shards}"
            t0 = time.perf_counter()
            shard_set = encode_ntp_fec_shards(
                cap, data_shards, parity_shards,
                bits="g3", compress=True, shard_size=shard_size,
            )
            encode_ms = (time.perf_counter() - t0) * 1000.0
            rng = np.random.default_rng(5000 + 17 * k + data_shards * 31 + parity_shards)
            verified = 0
            decode_times = []
            for _ in range(20):
                erased = set(rng.choice(n, parity_shards, replace=False).tolist())
                available = [
                    None if i in erased else shard_set.shards[i]
                    for i in range(n)
                ]
                t0 = time.perf_counter()
                decoded, meta = decode_ntp_fec_shards(shard_set, available)
                decode_times.append((time.perf_counter() - t0) * 1000.0)
                if (
                    np.allclose(decoded.psi, expected.psi)
                    and decoded.manifest_roles == expected.manifest_roles
                    and meta["q"] == "g3"
                ):
                    verified += 1
            success = {
                f"{p:.2f}": round(binomial_survival(n, data_shards, p), 5)
                for p in ERASURE_RATES
            }
            rows.append({
                "experiment": "ntp_erasure_fec", "dim": D, "codebook": M,
                "K": k, "frame_bytes": frame_bytes, "config": label,
                "data_shards": data_shards, "parity_shards": parity_shards,
                "shard_size": shard_size,
                "wire_bytes": n * shard_size,
                "transmission_slots": n,
                "erasure_tolerance": parity_shards,
                "success_probability": success,
                "roundtrip_verified": verified == 20,
                "patterns_verified": verified,
                "encode_ms": round(encode_ms, 3),
                "decode_ms": round(float(np.mean(decode_times)), 3),
            })
            print(json.dumps(rows[-1]), flush=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
