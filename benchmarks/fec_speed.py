"""GF(256) matrix-multiply and FEC encode/decode throughput benchmark.

Measures the optimized inner-dimension-broadcast GF(256) matrix multiply
against an inline legacy row-oriented reference on encode-shaped and
decode-shaped random matrices, verifies exact equality, and times warm
systematic Reed-Solomon encode plus data-only (systematic fast path) and
mixed data/parity decode paths across four (k, m, shard_size) configs.

Owner-run synthetic microbenchmark on one host; timings are wall-clock and
depend on NumPy/Python version and CPU. Not independent replication.

Output: benchmarks/fec_speed_results.jsonl
Run:    PYTHONPATH=src python benchmarks/fec_speed.py
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese.fec import (
    _MUL,
    _gf_mat_mul,
    decode_fec_packets,
    encode_fec_shards,
)

OUT = os.path.join(os.path.dirname(__file__), "fec_speed_results.jsonl")
CONFIGS = (
    (8, 4, 1024),
    (16, 16, 256),
    (32, 32, 128),
    (64, 64, 64),
)


def legacy_gf_mat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.uint8)
    b = np.asarray(b, dtype=np.uint8)
    out = np.zeros((a.shape[0], b.shape[1]), dtype=np.uint8)
    for i in range(a.shape[0]):
        acc = out[i]
        for t in range(a.shape[1]):
            coeff = int(a[i, t])
            if coeff:
                acc ^= _MUL[coeff][b[t]]
    return out


def timed(fn, repeats):
    fn()  # warm-up
    t0 = time.perf_counter()
    for _ in range(repeats):
        fn()
    return (time.perf_counter() - t0) / repeats


def main():
    rows = []
    for k, m, shard_size in CONFIGS:
        rng = np.random.default_rng(9100 + 17 * k + 31 * m + shard_size)
        data = rng.bytes(k * shard_size)
        # Warm generator-matrix cache once; measure warm encode (matrix build
        # is cached by (k, m) and amortized across subsequent encodes).
        encode_fec_shards(data, k, m, shard_size=shard_size)
        encode_ms = 1000.0 * timed(
            lambda: encode_fec_shards(data, k, m, shard_size=shard_size), 30
        )
        shards = encode_fec_shards(data, k, m, shard_size=shard_size)
        packets = shards.packetize()
        data_only = packets[:k]
        mixed = packets[:max(0, k - m)] + packets[k:]
        assert len(mixed) == k

        # GF matmul microbench: encode shape (m,k)x(k,shard), decode shape
        # (k,k)x(k,shard), dense random operands.
        matmul_rows = {}
        for label, rows_a in (("encode_shape", m), ("decode_shape", k)):
            a = rng.integers(0, 256, (rows_a, k), dtype=np.uint8)
            b = rng.integers(0, 256, (k, shard_size), dtype=np.uint8)
            new_val = _gf_mat_mul(a, b)
            old_val = legacy_gf_mat_mul(a, b)
            if not np.array_equal(new_val, old_val):
                raise AssertionError("optimized GF matmul diverged")
            legacy_ms = 1000.0 * timed(lambda: legacy_gf_mat_mul(a, b), 20)
            new_ms = 1000.0 * timed(lambda: _gf_mat_mul(a, b), 20)
            matmul_rows[label] = {
                "legacy_ms": round(legacy_ms, 4),
                "optimized_ms": round(new_ms, 4),
                "speedup": round(legacy_ms / new_ms, 3),
            }

        data_ms = 1000.0 * timed(lambda: decode_fec_packets(data_only), 100)
        mixed_repeat_ms = 1000.0 * timed(lambda: decode_fec_packets(mixed), 100)
        assert decode_fec_packets(data_only) == data
        assert decode_fec_packets(mixed) == data

        # Varied erasure subsets (cache-cold-ish inverse selection) plus
        # exact reconstruction verification.
        subsets = []
        for _ in range(24):
            idx = sorted(rng.choice(k + m, k, replace=False).tolist())
            subsets.append([packets[i] for i in idx])
        for subset in subsets:
            assert decode_fec_packets(subset) == data
        varied_calls = 96
        t0 = time.perf_counter()
        for j in range(varied_calls):
            decode_fec_packets(subsets[j % len(subsets)])
        varied_ms = 1000.0 * (time.perf_counter() - t0) / varied_calls

        row = {
            "experiment": "fec_speed", "data_shards": k, "parity_shards": m,
            "shard_size": shard_size, "payload_bytes": k * shard_size,
            "encode_warm_ms": round(encode_ms, 4),
            "encode_mb_per_s": round(
                (k * shard_size / (encode_ms / 1000.0)) / 1e6, 3
            ),
            "decode_data_only_ms": round(data_ms, 4),
            "decode_mixed_repeat_ms": round(mixed_repeat_ms, 4),
            "decode_varied_subset_ms": round(varied_ms, 4),
            "gf_matmul": matmul_rows,
            "reconstructions_verified": True,
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
