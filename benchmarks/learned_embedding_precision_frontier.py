"""Precision and byte-budget probe for caller-supplied learned embeddings.

The input NPZ must contain a two-dimensional ``embeddings`` array with one
model vector per candidate. Optional UTF-8 ``texts`` rows enable an explicit
raw-text byte baseline. The script does not download a model or infer that an
array is learned; caller-supplied model and dataset identifiers are recorded.

Codebook subsets are independently sampled (overlap across subsets is allowed)
from the fixed input pool. Bootstrap intervals therefore describe subset-seed
variation conditional on that pool, not independent datasets or models.

Example:
    PYTHONPATH=src python benchmarks/learned_embedding_precision_frontier.py \
      --input embeddings.npz --model-id MODEL --dataset-id DATASET
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import HolographicThoughtCapsule, decode_ntp_bytes, encode_ntp_bytes


M = 256
RATIOS = (0.875, 1.0, 1.125, 1.25)
PRECISIONS = ("f16", "i4", "g4")
DECODERS = ("single", "greedy", "refine8")
ROLE_NAMESPACE_SEED = 2026
CODEBOOK_SEED_BASE = 7_300_001
CODEBOOK_SEED_STRIDE = 7_919
CAPSULE_SEED_BASE = 409_009
CAPSULE_SEED_STRIDE = 104_729
HEADER_BYTES = 16
DEFAULT_OUT = os.path.join(os.path.dirname(__file__), "learned_embedding_precision_frontier_results.jsonl")


def _bootstrap_ci(values: list[float], seed: int, n_boot: int) -> list[float] | None:
    data = np.asarray(values, dtype=np.float64)
    if len(data) < 2:
        return None
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(data), size=(n_boot, len(data)))
    means = data[indices].mean(axis=1)
    return [round(float(np.percentile(means, 2.5)), 4),
            round(float(np.percentile(means, 97.5)), 4)]


def _encode(capsule: HolographicThoughtCapsule, precision: str) -> bytes:
    if precision == "f16":
        return encode_ntp_bytes(capsule, quantize_fp16=True)
    return encode_ntp_bytes(capsule, bits=4 if precision == "i4" else "g4")


def _score(capsule, roles, names, codebook, truth):
    scores = {}
    timings = {}
    started = time.perf_counter()
    scores["single"] = {
        role: capsule.decode_against_codebook(role, names, codebook)[0][0]
        for role in roles
    }
    timings["single"] = time.perf_counter() - started

    started = time.perf_counter()
    greedy = capsule.decode_all_residual(roles, names, codebook, refine_passes=0)
    scores["greedy"] = {role: item[0] for role, item in greedy.items()}
    timings["greedy"] = time.perf_counter() - started

    started = time.perf_counter()
    refined = capsule.decode_all_residual(roles, names, codebook, refine_passes=8)
    scores["refine8"] = {role: item[0] for role, item in refined.items()}
    timings["refine8"] = time.perf_counter() - started

    accuracy = {
        decoder: sum(scores[decoder][role] == truth[role] for role in roles) / len(roles)
        for decoder in DECODERS
    }
    return accuracy, timings


def _load_pool(path: str, vectors_key: str, texts_key: str | None):
    with np.load(path, allow_pickle=False) as archive:
        if vectors_key not in archive:
            raise ValueError(f"NPZ is missing vectors key {vectors_key!r}")
        vectors = np.asarray(archive[vectors_key], dtype=np.float64)
        texts = None
        if texts_key and texts_key in archive:
            texts = np.asarray(archive[texts_key])

    if vectors.ndim != 2 or vectors.shape[1] < 16 or vectors.shape[1] % 2:
        raise ValueError("embeddings must be a 2-D matrix with even dimension >= 16")
    if vectors.shape[0] < M or not np.isfinite(vectors).all():
        raise ValueError(f"need at least {M} finite embedding rows")
    norms = np.linalg.norm(vectors, axis=1)
    if np.any(norms <= 1e-12):
        raise ValueError("zero-norm embedding rows are not allowed")
    vectors = vectors / norms[:, None]

    if texts is not None:
        if texts.ndim != 1 or len(texts) != len(vectors) or texts.dtype.kind not in "US":
            raise ValueError("texts must be a one-dimensional UTF-8/Unicode array aligned with embeddings")
        texts = [str(value) for value in texts]
    return vectors, texts


def _direct_baselines(k: int, indices: np.ndarray, texts: list[str] | None) -> dict:
    # Roles are transmitted in their fixed r0..r(K-1) order. Each value index
    # uses ceil(log2(M)) bits and each weight uses one byte.
    index_bytes = HEADER_BYTES + k * (math.ceil(math.log2(M) / 8) + 1)
    text_bytes = None
    if texts is not None:
        text_bytes = HEADER_BYTES + sum(2 + len(texts[int(i)].encode("utf-8")) + 1 for i in indices)
    return {
        "direct_index_bytes": int(index_bytes),
        "direct_index_top1": 1.0,
        "direct_text_bytes": int(text_bytes) if text_bytes is not None else None,
        "direct_text_top1": 1.0 if texts is not None else None,
    }


def _run_codebook(codebook_index, vectors, texts, capsules_per_cell):
    codebook_seed = CODEBOOK_SEED_BASE + CODEBOOK_SEED_STRIDE * codebook_index
    subset_rng = np.random.default_rng(codebook_seed)
    subset_indices = subset_rng.choice(len(vectors), M, replace=False)
    codebook = vectors[subset_indices]
    names = [f"c{i}" for i in range(M)]
    capsule_seed = CAPSULE_SEED_BASE + CAPSULE_SEED_STRIDE * codebook_index
    rng = np.random.default_rng(capsule_seed)
    records = []

    for ratio in RATIOS:
        k = int(round(ratio * vectors.shape[1] / math.log2(M)))
        if not 1 <= k < M:
            raise ValueError(f"ratio {ratio} gives invalid K={k} for d={vectors.shape[1]}, M={M}")
        roles = [f"r{i}" for i in range(k)]
        trials = {precision: {decoder: [] for decoder in DECODERS} for precision in PRECISIONS}
        timings = {precision: {decoder: [] for decoder in DECODERS} for precision in PRECISIONS}
        cosines = {precision: [] for precision in PRECISIONS}
        frame_sizes = {precision: [] for precision in PRECISIONS}
        index_sizes = []
        text_sizes = []

        for _ in range(capsules_per_cell):
            selected = rng.choice(M, k, replace=False)
            weights = rng.uniform(0.5, 1.0, k)
            source = HolographicThoughtCapsule(dim=vectors.shape[1], namespace_seed=ROLE_NAMESPACE_SEED)
            truth = {}
            for i, role in enumerate(roles):
                source.write_branch(role, codebook[selected[i]], float(weights[i]))
                truth[role] = names[int(selected[i])]
            base = _direct_baselines(k, subset_indices[selected], texts)
            index_sizes.append(base["direct_index_bytes"])
            if base["direct_text_bytes"] is not None:
                text_sizes.append(base["direct_text_bytes"])

            for precision in PRECISIONS:
                frame = _encode(source, precision)
                transmitted, _ = decode_ntp_bytes(frame)
                denominator = (np.linalg.norm(source.psi) + 1e-15) * (np.linalg.norm(transmitted.psi) + 1e-15)
                cosines[precision].append(float(np.dot(source.psi, transmitted.psi) / denominator))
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
                "capsule_seed": capsule_seed,
                "dimension": int(vectors.shape[1]),
                "codebook_size": M,
                "k": k,
                "actual_ratio": round(k * math.log2(M) / vectors.shape[1], 6),
                "precision": precision,
                "capsules": capsules_per_cell,
                "frame_bytes": int(round(float(np.mean(frame_sizes[precision])))),
                "mean_transmit_vector_cosine": round(float(np.mean(cosines[precision])), 6),
                "direct_index_bytes": int(round(float(np.mean(index_sizes)))),
                "direct_text_bytes": int(round(float(np.mean(text_sizes))) if text_sizes else 0) if texts else None,
                "direct_index_top1": 1.0,
                "direct_text_top1": 1.0 if texts is not None else None,
                "per_capsule_top1": {
                    decoder: [round(float(value), 6) for value in trials[precision][decoder]]
                    for decoder in DECODERS
                },
                "per_capsule_ms": {
                    decoder: [round(float(value * 1000), 3) for value in timings[precision][decoder]]
                    for decoder in DECODERS
                },
            })
    return records


def _summaries(raw, bootstrap, seed):
    summaries = []
    for k in sorted({row["k"] for row in raw}):
        for precision in PRECISIONS:
            rows = [row for row in raw if row["k"] == k and row["precision"] == precision]
            for decoder_index, decoder in enumerate(DECODERS):
                cluster_means = [float(np.mean(row["per_capsule_top1"][decoder])) for row in rows]
                summaries.append({
                    "record_type": "summary",
                    "k": k,
                    "precision": precision,
                    "decoder": decoder,
                    "codebook_subsets": len(cluster_means),
                    "mean_top1": round(float(np.mean(cluster_means)), 4),
                    "sd_between_subsets": round(float(np.std(cluster_means, ddof=1)), 4),
                    "ci95_subset_bootstrap": _bootstrap_ci(cluster_means, seed + k + decoder_index, bootstrap),
                })

        by_index = {row["codebook_index"]: row for row in raw if row["k"] == k}
        for decoder_index, decoder in enumerate(DECODERS):
            deltas = []
            for index in sorted(by_index):
                rows = [row for row in raw if row["k"] == k and row["codebook_index"] == index]
                by_precision = {row["precision"]: row for row in rows}
                delta = (float(np.mean(by_precision["g4"]["per_capsule_top1"][decoder]))
                         - float(np.mean(by_precision["i4"]["per_capsule_top1"][decoder])))
                deltas.append(delta)
            summaries.append({
                "record_type": "paired_delta",
                "k": k,
                "comparison": "g4_minus_i4",
                "decoder": decoder,
                "independent_subset_seeds": len(deltas),
                "mean_top1_delta": round(float(np.mean(deltas)), 4),
                "mean_top1_delta_percentage_points": round(100 * float(np.mean(deltas)), 2),
                "ci95_subset_bootstrap": _bootstrap_ci(deltas, seed + 31337 + k + decoder_index, bootstrap),
                "per_subset_delta": [round(float(value), 6) for value in deltas],
            })
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="NPZ with learned embedding vectors")
    parser.add_argument("--vectors-key", default="embeddings")
    parser.add_argument("--texts-key", default="texts", help="optional aligned Unicode text array; use empty string to disable")
    parser.add_argument("--model-id", required=True, help="pinned model name and revision")
    parser.add_argument("--dataset-id", required=True, help="dataset name and revision/split")
    parser.add_argument("--codebooks", type=int, default=50)
    parser.add_argument("--capsules-per-cell", type=int, default=4)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261231)
    parser.add_argument("--output", default=DEFAULT_OUT)
    args = parser.parse_args()
    if args.codebooks < 2 or args.capsules_per_cell < 1 or args.bootstrap < 100:
        parser.error("need >=2 codebooks, >=1 capsule/cell, and >=100 bootstrap draws")

    vectors, texts = _load_pool(args.input, args.vectors_key, args.texts_key or None)
    rows = []
    with open(args.input, "rb") as source_file:
        input_hash = __import__("hashlib").sha256(source_file.read()).hexdigest()
    metadata = {
        "record_type": "metadata",
        "scope": "learned-embedding codebook subsets sampled from caller-supplied fixed pool",
        "input_sha256": input_hash,
        "model_id": args.model_id,
        "dataset_id": args.dataset_id,
        "pool_rows": int(vectors.shape[0]),
        "dimension": int(vectors.shape[1]),
        "codebook_size": M,
        "codebooks": args.codebooks,
        "capsules_per_codebook_load": args.capsules_per_cell,
        "bootstrap_seed": args.seed,
        "ratios": list(RATIOS),
        "precisions": list(PRECISIONS),
        "decoders": list(DECODERS),
        "role_namespace_seed": ROLE_NAMESPACE_SEED,
        "codebook_seed_formula": f"{CODEBOOK_SEED_BASE} + {CODEBOOK_SEED_STRIDE} * codebook_index",
        "capsule_seed_formula": f"{CAPSULE_SEED_BASE} + {CAPSULE_SEED_STRIDE} * codebook_index",
        "bootstrap_resamples": args.bootstrap,
        "texts_available": texts is not None,
        "direct_index_baseline": "shared codebook; role order known; one value-index byte + one weight byte/role + 16-byte header",
        "direct_text_baseline": "optional; UTF-8 text + uint8 weight per role + 16-byte header",
        "subset_ci_scope": "independently seeded subsets conditional on the fixed input pool; not independent datasets/models",
        "python": sys.version.split()[0],
        "numpy": np.__version__,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    started = time.perf_counter()
    with open(args.output, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(metadata, sort_keys=True) + "\n")
        for index in range(args.codebooks):
            codebook_rows = _run_codebook(index, vectors, texts, args.capsules_per_cell)
            rows.extend(codebook_rows)
            for row in codebook_rows:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
            handle.flush()
            print(json.dumps({"codebooks_done": index + 1, "total": args.codebooks,
                              "elapsed_sec": round(time.perf_counter() - started, 1)}), flush=True)
        summary = _summaries(rows, args.bootstrap, args.seed)
        for row in summary:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
        handle.flush()
    print(json.dumps({"complete": True, "raw_cells": len(rows), "summary_rows": len(summary),
                      "elapsed_sec": round(time.perf_counter() - started, 2),
                      "output": os.path.abspath(args.output)}, indent=2))


if __name__ == "__main__":
    main()
