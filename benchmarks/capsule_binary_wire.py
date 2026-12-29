"""Wire-size comparison: JSON baseline vs NTP1 URI vs raw/compressed binary bytes.

At d=1024 and selected K, build a capsule of K unit-unitary branches, then
measure serialized sizes for the same capsule content:

  json_branches : JSON array [{"role":..., "concept":...}, ...] (text baseline)
  uri_f16/i8/i4 : encode_ntp_uri(...) character count
  bin_f16/i8/i4 : encode_ntp_bytes(...) byte length (raw frame)
  bin_i4_zlib_bytes : zlib-compressed i4 frame byte length

Run:  PYTHONPATH=src python benchmarks/capsule_binary_wire.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import (
    HolographicThoughtCapsule,
    encode_ntp_bytes,
    encode_ntp_uri,
    sample_unitary_codebook,
)

OUT = os.path.join(os.path.dirname(__file__), "capsule_binary_wire_results.jsonl")


def main():
    dim, m = 1024, 256
    names = [f"c{i}" for i in range(m)]
    _, cb = sample_unitary_codebook(names, dim)
    rows = []
    for k in (16, 32, 64):
        roles = [f"role{i}" for i in range(k)]
        cap = HolographicThoughtCapsule(dim=dim)
        rng = np.random.default_rng(20261230 + k)
        idx = rng.choice(m, k, replace=False)
        branch_json = []
        for i in range(k):
            cap.write_branch(roles[i], cb[idx[i]], 1.0)
            branch_json.append({"role": roles[i], "concept": names[idx[i]]})
        json_bytes = len(json.dumps(branch_json).encode("utf-8"))
        row = {
            "dim": dim, "k": k, "codebook": m,
            "json_branches_bytes": json_bytes,
            "uri_f16_chars": len(encode_ntp_uri(cap)),
            "uri_i8_chars": len(encode_ntp_uri(cap, bits=8)),
            "uri_i4_chars": len(encode_ntp_uri(cap, bits=4)),
            "bin_f16_bytes": len(encode_ntp_bytes(cap)),
            "bin_i8_bytes": len(encode_ntp_bytes(cap, bits=8)),
            "bin_i4_bytes": len(encode_ntp_bytes(cap, bits=4)),
            "bin_i4_zlib_bytes": len(encode_ntp_bytes(cap, bits=4, compress=True)),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
