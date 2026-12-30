"""Independent-codebook follow-up for the joint-decoder precision frontier.

Question: does Gaussian Lloyd-Max g4 preserve refined joint-retrieval quality
relative to uniform i4 when the codebook itself is independently regenerated?

Default protocol: d=1024, M=256, K in {112,128,144,160}; 12 independently
seeded unitary codebooks, two capsule draws per load shared across codebooks,
and paired f16, i4, g4 wire round-trips. The optional independent capsule-seed
mode supports the prospective 50-codebook follow-up. Compare single-role,
greedy joint residual decode, and 8-pass refinement. This is synthetic
evidence only.

Run:
    PYTHONPATH=src python benchmarks/independent_codebook_precision_frontier.py

Use ``--codebooks`` and ``--capsules-per-cell`` for a smaller smoke run.
"""

from __future__ import annotations

import argparse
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


DIM = 1024
CODEBOOK_SIZE = 256
LOADS = (112, 128, 144, 160)
PRECISIONS = ("f16", "i4", "g4")
DECODERS = ("single", "greedy", "refine8")
MASTER_SEED = 20261230
ROLE_NAMESPACE_SEED = 2026
CAPSULE_SEED_BASE = 409_009
CAPSULE_SEED_STRIDE = 104_729
DEFAULT_OUT = os.path.join(os.path.dirname(__file__), "independent_codebook_precision_frontier_results.jsonl")


def _bootstrap_ci(codebook_means: list[float], seed: int, n_boot: int = 10000) -> list[float] | None:
    values = np.asarray(codebook_means, dtype=np.float64)
    if len(values) < 2:
        return None
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[samples].mean(axis=1)
    return [
        round(float(np.percentile(means, 2.5)), 4),
        round(float(np.percentile(means, 97.5)), 4),
    ]


def _encode_precision(cap: HolographicThoughtCapsule, precision: str) -> bytes:
    if precision == "f16":
        return encode_ntp_bytes(cap, quantize_fp16=True)
    if precision == "i4":
        return encode_ntp_bytes(cap, bits=4)
    if precision == "g4":
        return encode_ntp_bytes(cap, bits="g4")
    raise ValueError(f"unsupported precision: {precision}")


def _score(capsule, roles, names, codebook, truth):
    started = time.perf_counter()
    single = {
        role: capsule.decode_against_codebook(role, names, codebook)[0][0]
        for role in roles
    }
    single_time = time.perf_counter() - started

    started = time.perf_counter()
    greedy = capsule.decode_all_residual(roles, names, codebook, refine_passes=0)
    greedy_time = time.perf_counter() - started

    started = time.perf_counter()
    refined = capsule.decode_all_residual(roles, names, codebook, refine_passes=8)
    refine_time = time.perf_counter() - started

    decoded = {
        "single": single,
        "greedy": {role: item[0] for role, item in greedy.items()},
        "refine8": {role: item[0] for role, item in refined.items()},
    }
    correct = {
        name: sum(decoded[name][role] == truth[role] for role in roles) / len(roles)
        for name in DECODERS
    }
    return correct, {
        "single": single_time,
        "greedy": greedy_time,
        "refine8": refine_time,
    }


def _run_codebook(
    codebook_index: int,
    capsules_per_cell: int,
    capsule_seed_mode: str,
) -> list[dict]:
    codebook_seed = 910_007 + 7919 * codebook_index
    names = [f"c{i}" for i in range(CODEBOOK_SIZE)]
    _, codebook = sample_unitary_codebook(names, DIM, namespace_seed=codebook_seed)
    capsule_seed = (
        MASTER_SEED if capsule_seed_mode == "shared"
        else CAPSULE_SEED_BASE + CAPSULE_SEED_STRIDE * codebook_index
    )
    # "shared" holds branch choices and weights fixed across codebooks;
    # "independent" samples separate capsule groups for the broader follow-up.
    rng = np.random.default_rng(capsule_seed)
    records = []

    for k in LOADS:
        roles = [f"r{i}" for i in range(k)]
        trials = {precision: {decoder: [] for decoder in DECODERS} for precision in PRECISIONS}
        timings = {precision: {decoder: [] for decoder in DECODERS} for precision in PRECISIONS}
        vector_cosines = {precision: [] for precision in PRECISIONS}
        frame_sizes = {precision: [] for precision in PRECISIONS}

        for _ in range(capsules_per_cell):
            indices = rng.choice(CODEBOOK_SIZE, k, replace=False)
            weights = rng.uniform(0.5, 1.0, k)
            source = HolographicThoughtCapsule(dim=DIM, namespace_seed=ROLE_NAMESPACE_SEED)
            truth = {}
            for i, role in enumerate(roles):
                source.write_branch(role, codebook[indices[i]], float(weights[i]))
                truth[role] = names[int(indices[i])]

            for precision in PRECISIONS:
                frame = _encode_precision(source, precision)
                transmitted, _ = decode_ntp_bytes(frame)
                vector_cosines[precision].append(
                    float(np.dot(source.psi, transmitted.psi)
                          / ((np.linalg.norm(source.psi) + 1e-15)
                             * (np.linalg.norm(transmitted.psi) + 1e-15)))
                )
                frame_sizes[precision].append(len(frame))
                accuracy, elapsed = _score(transmitted, roles, names, codebook, truth)
                for decoder in DECODERS:
                    trials[precision][decoder].append(accuracy[decoder])
                    timings[precision][decoder].append(elapsed[decoder])

        for precision in PRECISIONS:
            records.append({
                "record_type": "codebook_cell",
                "codebook_index": codebook_index,
                "codebook_seed": codebook_seed,
                "capsule_draw_seed": capsule_seed,
                "dim": DIM,
                "codebook_size": CODEBOOK_SIZE,
                "k": k,
                "counting_ratio": round(k * np.log2(CODEBOOK_SIZE) / DIM, 3),
                "precision": precision,
                "capsules": capsules_per_cell,
                "branches": k * capsules_per_cell,
                "frame_bytes": int(round(float(np.mean(frame_sizes[precision])))),
                "mean_transmit_vector_cosine": round(float(np.mean(vector_cosines[precision])), 6),
                "per_capsule_top1": {
                    decoder: [round(float(x), 6) for x in trials[precision][decoder]]
                    for decoder in DECODERS
                },
                "per_capsule_ms": {
                    decoder: [round(1000.0 * float(x), 3) for x in timings[precision][decoder]]
                    for decoder in DECODERS
                },
            })
    return records


def _summaries(raw: list[dict], n_boot: int) -> list[dict]:
    summaries = []
    groups = {}
    for row in raw:
        key = (row["k"], row["precision"])
        groups.setdefault(key, []).append(row)

    for (k, precision), rows in sorted(groups.items()):
        ratio = rows[0]["counting_ratio"]
        for decoder_index, decoder in enumerate(DECODERS):
            seed_means = [float(np.mean(row["per_capsule_top1"][decoder])) for row in rows]
            summaries.append({
                "record_type": "summary",
                "k": k,
                "counting_ratio": ratio,
                "precision": precision,
                "decoder": decoder,
                "codebooks": len(seed_means),
                "capsules_per_codebook": int(rows[0]["capsules"]),
                "mean_top1": round(float(np.mean(seed_means)), 4),
                "sd_between_codebooks": round(float(np.std(seed_means, ddof=1)), 4),
                "ci95_codebook_cluster_bootstrap": _bootstrap_ci(
                    seed_means, MASTER_SEED + 997 * k + decoder_index + 17 * PRECISIONS.index(precision), n_boot
                ),
            })

    for k in LOADS:
        by_seed = {}
        for row in raw:
            if row["k"] == k:
                by_seed.setdefault(row["codebook_index"], {})[row["precision"]] = row
        for decoder_index, decoder in enumerate(DECODERS):
            deltas = [
                float(np.mean(pair["g4"]["per_capsule_top1"][decoder]))
                - float(np.mean(pair["i4"]["per_capsule_top1"][decoder]))
                for pair in by_seed.values()
            ]
            summaries.append({
                "record_type": "paired_delta",
                "k": k,
                "counting_ratio": round(k * np.log2(CODEBOOK_SIZE) / DIM, 3),
                "comparison": "g4_minus_i4",
                "decoder": decoder,
                "independent_codebooks": len(deltas),
                "mean_top1_delta": round(float(np.mean(deltas)), 4),
                "mean_top1_delta_percentage_points": round(100.0 * float(np.mean(deltas)), 2),
                "ci95_codebook_cluster_bootstrap": _bootstrap_ci(
                    deltas, MASTER_SEED + 31337 + 101 * k + decoder_index, n_boot
                ),
                "per_codebook_delta": [round(float(x), 6) for x in deltas],
            })
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--codebooks", type=int, default=12)
    parser.add_argument("--capsules-per-cell", type=int, default=2)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--capsule-seed-mode", choices=("shared", "independent"), default="shared")
    parser.add_argument("--output", default=DEFAULT_OUT)
    args = parser.parse_args()
    if args.codebooks < 2 or args.capsules_per_cell < 1 or args.bootstrap < 100:
        parser.error("need >=2 codebooks, >=1 capsule/cell, and >=100 bootstrap draws")

    started = time.perf_counter()
    meta = {
        "record_type": "metadata",
        "scope": "owner-run synthetic joint-decoder study; not independent replication",
        "question": "paired f16/i4/g4 precision comparison across independently generated codebooks",
        "dim": DIM,
        "codebook_size": CODEBOOK_SIZE,
        "loads": list(LOADS),
        "precisions": list(PRECISIONS),
        "decoders": list(DECODERS),
        "codebooks": args.codebooks,
        "capsules_per_codebook_load_precision": args.capsules_per_cell,
        "branches_per_codebook_load": {str(k): k * args.capsules_per_cell for k in LOADS},
        "master_seed": MASTER_SEED,
        "capsule_seed_mode": args.capsule_seed_mode,
        "capsule_draws_shared_across_codebooks": args.capsule_seed_mode == "shared",
        "capsule_draw_seed_formula": (
            str(MASTER_SEED) if args.capsule_seed_mode == "shared"
            else f"{CAPSULE_SEED_BASE} + {CAPSULE_SEED_STRIDE} * codebook_index"
        ),
        "role_namespace_seed": ROLE_NAMESPACE_SEED,
        "codebook_seed_formula": "910007 + 7919 * codebook_index",
        "python": platform.python_version(),
        "numpy": np.__version__,
    }

    raw = []
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(meta, sort_keys=True) + "\n")
        handle.flush()
        for codebook_index in range(args.codebooks):
            codebook_rows = _run_codebook(
                codebook_index, args.capsules_per_cell, args.capsule_seed_mode
            )
            raw.extend(codebook_rows)
            for row in codebook_rows:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
            handle.flush()
            elapsed = time.perf_counter() - started
            print(json.dumps({"progress_codebooks": codebook_index + 1,
                              "total_codebooks": args.codebooks,
                              "elapsed_sec": round(elapsed, 1)}), flush=True)
        summary = _summaries(raw, args.bootstrap)
        for row in summary:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
        handle.flush()

    print(json.dumps({"complete": True, "raw_cells": len(raw),
                      "summary_rows": len(summary),
                      "elapsed_sec": round(time.perf_counter() - started, 2),
                      "output": os.path.abspath(args.output)}, indent=2))


if __name__ == "__main__":
    main()
