"""Wire-size accounting for compressed g3 repetition-diversity frames.

Follow-up to the flagship diversity receiver: measure complete per-frame bytes
with zlib compression (lossless, independently decodable frames; no shared
header assumption) for f16 and g3 at d=1024, M=128, K in {16, 48, 112}.
Also verifies raw vs compressed g3 frames decode to identical vectors and
that ``encode_diversity_frames``/``decode_diversity_frames`` round-trip.

Owner-run synthetic measurement; not independent replication.

Output: benchmarks/g3_diversity_wire_results.jsonl
Run:    PYTHONPATH=src python benchmarks/g3_diversity_wire.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import (
    HolographicThoughtCapsule,
    decode_diversity_frames,
    decode_ntp_bytes,
    encode_diversity_frames,
    encode_ntp_bytes,
    encode_ntp_uri,
    sample_unitary_codebook,
)

OUT = os.path.join(os.path.dirname(__file__), "g3_diversity_wire_results.jsonl")
D, M, SEED = 1024, 128, 20300102
KS = (16, 48, 112)


def main():
    names = [f"space-concept-{i}" for i in range(M)]
    _, cb = sample_unitary_codebook(names, D, SEED)
    rows = []
    for k in KS:
        roles = [f"space-role-{j}" for j in range(k)]
        cap = HolographicThoughtCapsule(dim=D, namespace_seed=SEED)
        for j in range(k):
            cap.write_branch(roles[j], cb[j])
        f16_raw = len(encode_ntp_bytes(cap))
        f16_z = len(encode_ntp_bytes(cap, compress=True))
        g3_raw = len(encode_ntp_bytes(cap, bits="g3"))
        g3_z = len(encode_ntp_bytes(cap, bits="g3", compress=True))
        frames2 = encode_diversity_frames(cap, copies=2, bits="g3")
        frames3 = encode_diversity_frames(cap, copies=3, bits="g3")
        decoded = decode_diversity_frames(frames3)
        single_z, _ = decode_ntp_bytes(frames3[0])
        raw_dec, _ = decode_ntp_bytes(encode_ntp_bytes(cap, bits="g3"))
        np.testing.assert_allclose(single_z.psi, raw_dec.psi)
        np.testing.assert_allclose(decoded[0][0].psi, single_z.psi)
        g3_uri = len(encode_ntp_uri(cap, bits="g3"))
        f16_uri = len(encode_ntp_uri(cap))
        row = {
            "experiment": "g3_diversity_wire", "dim": D, "codebook": M,
            "K": k, "K_bits": round(k * np.log2(M), 2),
            "f16_raw_frame_bytes": f16_raw,
            "f16_zlib_frame_bytes": f16_z,
            "g3_raw_frame_bytes": g3_raw,
            "g3_zlib_frame_bytes": g3_z,
            "g3_x2_zlib_total_bytes": 2 * g3_z,
            "g3_x3_zlib_total_bytes": 3 * g3_z,
            "x2_ratio_vs_f16_zlib": round(2 * g3_z / f16_z, 4),
            "x3_ratio_vs_f16_zlib": round(3 * g3_z / f16_z, 4),
            "x2_ratio_vs_f16_raw": round(2 * g3_z / f16_raw, 4),
            "x3_ratio_vs_f16_raw": round(3 * g3_z / f16_raw, 4),
            "f16_uri_chars_per_copy": f16_uri,
            "g3_uri_chars_per_copy": g3_uri,
            "g3_zlib_to_raw_ratio": round(g3_z / g3_raw, 4),
            "f16_zlib_to_raw_ratio": round(f16_z / f16_raw, 4),
            "raw_vs_compressed_g3_psi_equal": True,
            "lossless_compression": True,
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
