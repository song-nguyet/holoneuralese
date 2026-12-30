"""Independent-codebook validation of Gaussian 3-bit g3 wire precision.

Follow-up to the paired 4/6-trial g3 study: compares f16, uniform i4,
Gaussian 4-bit g4, and Gaussian 3-bit g3 across 12 independently seeded
unitary codebooks, with paired capsules per codebook.

Protocol:
- d=1024, M=256, K in {112, 128} (heuristic counting ratios 0.875 and 1.0).
- Codebook seed for index i: 910007 + 7919*i (12 codebooks).
- Role namespace seed 2026; capsule draw seed per codebook
  409009 + 104729*i; 2 capsules/cell drawn with U(0.5,1) weights.
- Each source capsule is round-tripped through f16, i4, g4, and g3 frames;
  each decoded capsule is evaluated with single-role, greedy joint, and
  refine_passes=8 decoding.
- Frame size and transmit-vector cosine are recorded per precision.
- Bootstrap 95% percentile intervals (10,000 resamples) are computed over
  12 codebook-level means; paired g3-g4 and g3-i4 differences resample
  paired codebook differences.

All numbers are owner-run synthetic measurements on one Android/Termux VM,
not independent replication.

Output: benchmarks/g3_independent_codebooks_results.jsonl
Run:    PYTHONPATH=src python benchmarks/g3_independent_codebooks.py
"""
import json
import os
import platform
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import (
    HolographicThoughtCapsule,
    decode_ntp_bytes,
    encode_ntp_bytes,
    sample_unitary_codebook,
)

OUT = os.path.join(os.path.dirname(__file__), "g3_independent_codebooks_results.jsonl")
DIM, M = 1024, 256
LOADS = (112, 128)
PRECISIONS = ("f16", "i4", "g4", "g3")
DECODERS = ("single", "greedy", "refine8")
CODEBOOK_COUNT = 12
CAPSULES_PER_CELL = 2
MASTER_SEED = 20261230
ROLE_NAMESPACE_SEED = 2026
CAPSULE_SEED_BASE = 409_009
CAPSULE_SEED_STRIDE = 104_729


def _bootstrap_ci(values, seed, n_boot=10000):
    arr = np.asarray(values, dtype=np.float64)
    if arr.size < 2:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    return [round(float(np.percentile(means, 2.5)), 4),
            round(float(np.percentile(means, 97.5)), 4)]


def _encode(cap, precision):
    if precision == "f16":
        return encode_ntp_bytes(cap, quantize_fp16=True)
    if precision == "i4":
        return encode_ntp_bytes(cap, bits=4)
    if precision == "g4":
        return encode_ntp_bytes(cap, bits="g4")
    if precision == "g3":
        return encode_ntp_bytes(cap, bits="g3")
    raise ValueError(precision)


def _score(cap, roles, names, codebook, truth):
    single = {
        role: cap.decode_against_codebook(role, names, codebook)[0][0]
        for role in roles
    }
    greedy = cap.decode_all_residual(roles, names, codebook, refine_passes=0)
    refined = cap.decode_all_residual(roles, names, codebook, refine_passes=8)
    decoded = {
        "single": single,
        "greedy": {role: value[0] for role, value in greedy.items()},
        "refine8": {role: value[0] for role, value in refined.items()},
    }
    return {
        name: sum(decoded[name][role] == truth[role] for role in roles) / len(roles)
        for name in DECODERS
    }


def run_codebook(codebook_index):
    codebook_seed = 910_007 + 7919 * codebook_index
    names = [f"c{i}" for i in range(M)]
    _, cb = sample_unitary_codebook(names, DIM, namespace_seed=codebook_seed)
    capsule_seed = CAPSULE_SEED_BASE + CAPSULE_SEED_STRIDE * codebook_index
    rng = np.random.default_rng(capsule_seed)
    rows = []
    for k in LOADS:
        roles = [f"r{i}" for i in range(k)]
        stats = {
            p: {
                "cos": [], "bytes": [],
                "top1": {d: [] for d in DECODERS},
            }
            for p in PRECISIONS
        }
        for _ in range(CAPSULES_PER_CELL):
            idx = rng.choice(M, k, replace=False)
            weights = rng.uniform(0.5, 1.0, k)
            source = HolographicThoughtCapsule(dim=DIM, namespace_seed=ROLE_NAMESPACE_SEED)
            truth = {}
            for j, role in enumerate(roles):
                source.write_branch(role, cb[int(idx[j])], float(weights[j]))
                truth[role] = names[int(idx[j])]
            for precision in PRECISIONS:
                raw = _encode(source, precision)
                decoded, _meta = decode_ntp_bytes(raw)
                cos = float(
                    np.dot(source.psi, decoded.psi)
                    / ((np.linalg.norm(source.psi) + 1e-15)
                       * (np.linalg.norm(decoded.psi) + 1e-15))
                )
                stats[precision]["cos"].append(cos)
                stats[precision]["bytes"].append(len(raw))
                top1 = _score(decoded, roles, names, cb, truth)
                for decoder in DECODERS:
                    stats[precision]["top1"][decoder].append(top1[decoder])
        for precision in PRECISIONS:
            s = stats[precision]
            rows.append({
                "record_type": "codebook_cell",
                "codebook_index": codebook_index,
                "codebook_seed": codebook_seed,
                "capsule_draw_seed": capsule_seed,
                "dim": DIM, "codebook_size": M, "k": k,
                "counting_ratio": round(k * np.log2(M) / DIM, 3),
                "precision": precision,
                "capsules": CAPSULES_PER_CELL,
                "frame_bytes": int(round(float(np.mean(s["bytes"])))),
                "mean_transmit_vector_cosine": round(float(np.mean(s["cos"])), 6),
                "per_capsule_top1": {
                    decoder: [round(float(x), 6) for x in s["top1"][decoder]]
                    for decoder in DECODERS
                },
            })
    return rows


def summarize(raw):
    summaries = []
    for k in LOADS:
        for precision_index, precision in enumerate(PRECISIONS):
            rows = [r for r in raw if r["k"] == k and r["precision"] == precision]
            for decoder_index, decoder in enumerate(DECODERS):
                means = [float(np.mean(r["per_capsule_top1"][decoder])) for r in rows]
                summaries.append({
                    "record_type": "summary",
                    "k": k,
                    "counting_ratio": round(k * np.log2(M) / DIM, 3),
                    "precision": precision,
                    "decoder": decoder,
                    "codebooks": len(means),
                    "capsules_per_codebook": CAPSULES_PER_CELL,
                    "mean_top1": round(float(np.mean(means)), 4),
                    "sd_between_codebooks": round(float(np.std(means, ddof=1)), 4),
                    "ci95_codebook_cluster_bootstrap": _bootstrap_ci(
                        means,
                        MASTER_SEED + 997 * k + 17 * precision_index + decoder_index,
                    ),
                })
        by_codebook = {}
        for row in raw:
            if row["k"] == k:
                by_codebook.setdefault(row["codebook_index"], {})[row["precision"]] = row
        for decoder_index, decoder in enumerate(DECODERS):
            for comparison, left, right in (
                ("g3_minus_g4", "g3", "g4"),
                ("g3_minus_i4", "g3", "i4"),
            ):
                deltas = [
                    float(np.mean(pair[left]["per_capsule_top1"][decoder]))
                    - float(np.mean(pair[right]["per_capsule_top1"][decoder]))
                    for pair in by_codebook.values()
                ]
                summaries.append({
                    "record_type": "paired_delta",
                    "k": k,
                    "counting_ratio": round(k * np.log2(M) / DIM, 3),
                    "comparison": comparison,
                    "decoder": decoder,
                    "codebooks": len(deltas),
                    "mean_top1_delta": round(float(np.mean(deltas)), 4),
                    "mean_top1_delta_pp": round(100.0 * float(np.mean(deltas)), 2),
                    "ci95_codebook_cluster_bootstrap": _bootstrap_ci(
                        deltas,
                        MASTER_SEED + 31337 + 101 * k + 7 * decoder_index
                        + (0 if left == "g3" and right == "g4" else 1),
                    ),
                    "per_codebook_delta": [round(float(x), 6) for x in deltas],
                })
    return summaries


def main():
    started = time.perf_counter()
    rows = [{
        "record_type": "metadata",
        "scope": "owner-run synthetic independent-codebook g3 precision study; not independent replication",
        "question": f"paired {'/'.join(PRECISIONS)} precision comparison across 12 independently seeded codebooks",
        "dim": DIM, "codebook_size": M, "loads": list(LOADS),
        "precisions": list(PRECISIONS), "decoders": list(DECODERS),
        "codebooks": CODEBOOK_COUNT, "capsules_per_cell": CAPSULES_PER_CELL,
        "codebook_seed_formula": "910007 + 7919 * codebook_index",
        "capsule_draw_seed_formula": f"{CAPSULE_SEED_BASE} + {CAPSULE_SEED_STRIDE} * codebook_index",
        "role_namespace_seed": ROLE_NAMESPACE_SEED,
        "python": platform.python_version(), "numpy": np.__version__,
    }]
    raw = []
    for index in range(CODEBOOK_COUNT):
        crows = run_codebook(index)
        raw.extend(crows)
        rows.extend(crows)
        print(json.dumps({
            "progress_codebooks": index + 1,
            "total": CODEBOOK_COUNT,
            "elapsed_sec": round(time.perf_counter() - started, 1),
        }), flush=True)
    rows.extend(summarize(raw))
    with open(OUT, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    print(json.dumps({
        "complete": True, "raw_cells": len(raw),
        "summary_rows": len(rows) - len(raw) - 1,
        "elapsed_sec": round(time.perf_counter() - started, 2),
        "output": os.path.abspath(OUT),
    }, indent=2))


if __name__ == "__main__":
    main()
