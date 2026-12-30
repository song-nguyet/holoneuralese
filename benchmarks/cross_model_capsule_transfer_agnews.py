"""Preregistered MiniLM-to-BGE Holo capsule transfer on paired AG News text.

This script consumes only the two pinned local embedding NPZ files and emits
aggregate JSONL rows. It does not save source text or vectors to its output.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import HolographicThoughtCapsule, decode_ntp_bytes, encode_ntp_bytes


EXPECTED_ROWS = 7_600
DIMENSION = 384
CODEBOOK_SIZE = 256
ANCHOR_COUNTS = (256, 512, 1024)
LOADS = (16, 32, 48)
CONDITIONS = ("bge_self", "minilm_unaligned", "minilm_procrustes")
FORMATS = ("f16", "i4", "g4")
PRIMARY_FORMAT = "g4"
ROLE_NAMESPACE_SEED = 2026
ANCHOR_SEED_BASE = 8_100_001
ANCHOR_SEED_STRIDE = 7_919
CANDIDATE_SEED_BASE = 9_300_007
CANDIDATE_SEED_STRIDE = 104_729
CAPSULE_SEED_BASE = 10_030_019
CAPSULE_SEED_STRIDE = 13_007
HEADER_BYTES = 16
DEFAULT_BOOTSTRAP_SEED = 20_261_231


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_npz(path: str) -> tuple[np.ndarray, list[str]]:
    with np.load(path, allow_pickle=False) as archive:
        if "embeddings" not in archive or "texts" not in archive:
            raise ValueError(f"{path} must contain embeddings and texts")
        vectors = np.asarray(archive["embeddings"], dtype=np.float64)
        raw_texts = np.asarray(archive["texts"])
    if vectors.shape != (EXPECTED_ROWS, DIMENSION) or not np.isfinite(vectors).all():
        raise ValueError(f"unexpected embedding shape or non-finite values in {path}: {vectors.shape}")
    if raw_texts.ndim != 1 or len(raw_texts) != EXPECTED_ROWS or raw_texts.dtype.kind not in "US":
        raise ValueError(f"unexpected text pool in {path}")
    norms = np.linalg.norm(vectors, axis=1)
    if np.any(norms <= 1e-12):
        raise ValueError(f"zero vector in {path}")
    vectors /= norms[:, None]
    return vectors, [str(value) for value in raw_texts]


def _bootstrap_ci(values: list[float], seed: int, n_boot: int) -> list[float]:
    data = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(data), size=(n_boot, len(data)))
    means = data[indices].mean(axis=1)
    return [round(float(np.percentile(means, 2.5)), 6),
            round(float(np.percentile(means, 97.5)), 6)]


def _encode(capsule: HolographicThoughtCapsule, precision: str) -> bytes:
    if precision == "f16":
        return encode_ntp_bytes(capsule, quantize_fp16=True)
    return encode_ntp_bytes(capsule, bits=4 if precision == "i4" else "g4")


def _direct_fp16_top1(source_rows: np.ndarray, receiver_codebook: np.ndarray,
                      selected: np.ndarray) -> float:
    query = source_rows[selected].astype(np.float16).astype(np.float64)
    query /= np.maximum(np.linalg.norm(query, axis=1, keepdims=True), 1e-15)
    scores = query @ receiver_codebook.T
    return float(np.mean(np.argmax(scores, axis=1) == selected))


def _capsule_cell(
    source_rows: np.ndarray,
    receiver_codebook: np.ndarray,
    global_candidate_indices: np.ndarray,
    texts: list[str],
    selections: list[tuple[np.ndarray, np.ndarray]],
    precision: str,
) -> dict:
    names = [f"c{i}" for i in range(CODEBOOK_SIZE)]
    decoder_codebook = receiver_codebook
    direct_scores = []
    capsule_scores = []
    frame_sizes = []
    decode_seconds = []
    for selected, weights in selections:
        roles = [f"r{i}" for i in range(len(selected))]
        direct_scores.append(_direct_fp16_top1(source_rows, decoder_codebook, selected))
        capsule = HolographicThoughtCapsule(dim=DIMENSION, namespace_seed=ROLE_NAMESPACE_SEED)
        for index, role in enumerate(roles):
            capsule.write_branch(role, source_rows[int(selected[index])], float(weights[index]))
        frame = _encode(capsule, precision)
        received, _metadata = decode_ntp_bytes(frame)
        started = time.perf_counter()
        decoded = received.decode_all_residual(roles, names, decoder_codebook, refine_passes=8)
        decode_seconds.append(time.perf_counter() - started)
        capsule_scores.append(sum(decoded[role][0] == names[int(selected[i])]
                                  for i, role in enumerate(roles)) / len(roles))
        frame_sizes.append(len(frame))

    k = len(selections[0][0])
    index_bytes = HEADER_BYTES + 2 * k  # one byte codebook ID + one byte weight/role
    vector_bytes = HEADER_BYTES + k * (2 * DIMENSION + 1)  # fp16 mapped vector + uint8 weight
    text_sizes = []
    for selected, _weights in selections:
        text_sizes.append(HEADER_BYTES + sum(
            2 + len(texts[int(global_candidate_indices[int(i)])].encode("utf-8")) + 1
            for i in selected
        ))
    return {
        "per_capsule_top1": [round(value, 6) for value in capsule_scores],
        "per_capsule_direct_fp16_top1": [round(value, 6) for value in direct_scores],
        "per_capsule_frame_bytes": frame_sizes,
        "mean_decode_ms": round(1000 * float(np.mean(decode_seconds)), 3),
        "direct_index_bytes": index_bytes,
        "direct_index_top1": 1.0,
        "mean_raw_text_bytes": round(float(np.mean(text_sizes)), 3),
        "direct_text_top1": 1.0,
        "direct_fp16_vector_bytes": vector_bytes,
    }


def _selections_for_replicate(replicate: int) -> dict[int, list[tuple[np.ndarray, np.ndarray]]]:
    rng = np.random.default_rng(CAPSULE_SEED_BASE + CAPSULE_SEED_STRIDE * replicate)
    result = {}
    for k in LOADS:
        draws = []
        for _ in range(4):
            selected = rng.choice(CODEBOOK_SIZE, k, replace=False)
            weights = rng.uniform(0.5, 1.0, k)
            draws.append((selected, weights))
        result[k] = draws
    return result


def _run_replicate(replicate: int, minilm: np.ndarray, bge: np.ndarray,
                   texts: list[str], bootstrap_seed: int) -> list[dict]:
    anchor_seed = ANCHOR_SEED_BASE + ANCHOR_SEED_STRIDE * replicate
    candidate_seed = CANDIDATE_SEED_BASE + CANDIDATE_SEED_STRIDE * replicate
    anchor_permutation = np.random.default_rng(anchor_seed).permutation(EXPECTED_ROWS)
    max_anchor = anchor_permutation[:max(ANCHOR_COUNTS)]
    remaining = anchor_permutation[max(ANCHOR_COUNTS):]
    candidate_indices = np.random.default_rng(candidate_seed).choice(
        remaining, CODEBOOK_SIZE, replace=False,
    )
    a_candidate = minilm[candidate_indices]
    b_candidate = bge[candidate_indices]
    selections = _selections_for_replicate(replicate)
    rows = []

    for anchor_count in ANCHOR_COUNTS:
        a_anchor = minilm[anchor_permutation[:anchor_count]]
        b_anchor = bge[anchor_permutation[:anchor_count]]
        cross_covariance = a_anchor.T @ b_anchor
        u, singular_values, vt = np.linalg.svd(cross_covariance, full_matrices=True)
        transform = u @ vt
        rank = int(np.linalg.matrix_rank(cross_covariance))
        aligned = a_candidate @ transform
        aligned /= np.maximum(np.linalg.norm(aligned, axis=1, keepdims=True), 1e-15)
        pair_cosine = np.sum(aligned * b_candidate, axis=1)

        sources = {
            "bge_self": b_candidate,
            "minilm_unaligned": a_candidate,
            "minilm_procrustes": aligned,
        }
        source_cosines = {
            "bge_self": np.sum(b_candidate * b_candidate, axis=1),
            "minilm_unaligned": np.sum(a_candidate * b_candidate, axis=1),
            "minilm_procrustes": pair_cosine,
        }

        for k in LOADS:
            for condition in CONDITIONS:
                for precision in ("g4",):
                    result = _capsule_cell(
                        sources[condition], b_candidate, candidate_indices,
                        texts, selections[k], precision,
                    )
                    rows.append({
                        "record_type": "cell",
                        "replicate": replicate,
                        "anchor_count": anchor_count,
                        "anchor_rank": rank,
                        "anchor_smallest_singular": round(float(singular_values[-1]), 9),
                        "k": k,
                        "condition": condition,
                        "precision": precision,
                        "paired_mean_cosine": round(float(np.mean(source_cosines[condition])), 6),
                        **result,
                    })

        # Registered precision ablation at the primary anchor/load cell.
        if anchor_count == 512:
            for condition in CONDITIONS:
                for precision in ("f16", "i4"):
                    result = _capsule_cell(
                        sources[condition], b_candidate, candidate_indices,
                        texts, selections[32], precision,
                    )
                    rows.append({
                        "record_type": "cell",
                        "replicate": replicate,
                        "anchor_count": anchor_count,
                        "anchor_rank": rank,
                        "anchor_smallest_singular": round(float(singular_values[-1]), 9),
                        "k": 32,
                        "condition": condition,
                        "precision": precision,
                        "paired_mean_cosine": round(float(np.mean(source_cosines[condition])), 6),
                        **result,
                    })
    return rows


def _summarize(raw: list[dict], bootstrap: int, seed: int) -> list[dict]:
    output = []
    for anchor_count in ANCHOR_COUNTS:
        for k in LOADS:
            precisions = ("g4", "f16", "i4") if anchor_count == 512 and k == 32 else ("g4",)
            for precision in precisions:
                for condition in CONDITIONS:
                    cells = [r for r in raw if r["anchor_count"] == anchor_count and r["k"] == k
                             and r["precision"] == precision and r["condition"] == condition]
                    cluster_values = [float(np.mean(r["per_capsule_top1"])) for r in cells]
                    direct_values = [float(np.mean(r["per_capsule_direct_fp16_top1"])) for r in cells]
                    cosine_values = [float(r["paired_mean_cosine"]) for r in cells]
                    output.append({
                        "record_type": "summary",
                        "anchor_count": anchor_count,
                        "k": k,
                        "precision": precision,
                        "condition": condition,
                        "replicates": len(cells),
                        "mean_top1": round(float(np.mean(cluster_values)), 6),
                        "ci95_replicate_bootstrap": _bootstrap_ci(
                            cluster_values, seed + anchor_count + k + CONDITIONS.index(condition), bootstrap,
                        ),
                        "mean_direct_fp16_top1": round(float(np.mean(direct_values)), 6),
                        "mean_paired_cosine": round(float(np.mean(cosine_values)), 6),
                        "mean_frame_bytes": round(float(np.mean([np.mean(r["per_capsule_frame_bytes"]) for r in cells])), 3),
                        "mean_direct_index_bytes": round(float(np.mean([r["direct_index_bytes"] for r in cells])), 3),
                        "mean_raw_text_bytes": round(float(np.mean([r["mean_raw_text_bytes"] for r in cells])), 3),
                        "direct_fp16_vector_bytes": cells[0]["direct_fp16_vector_bytes"],
                    })

            if k in LOADS:
                for contrast in ("minilm_procrustes_minus_minilm_unaligned",
                                 "minilm_procrustes_minus_bge_self"):
                    left, right = contrast.split("_minus_")
                    # For minilm_procrustes, split preserves its internal underscore;
                    # map exact labels explicitly instead of parsing the name.
                    if contrast == "minilm_procrustes_minus_minilm_unaligned":
                        left, right = "minilm_procrustes", "minilm_unaligned"
                    else:
                        left, right = "minilm_procrustes", "bge_self"
                    left_rows = {r["replicate"]: r for r in raw if r["anchor_count"] == anchor_count
                                 and r["k"] == k and r["precision"] == "g4" and r["condition"] == left}
                    right_rows = {r["replicate"]: r for r in raw if r["anchor_count"] == anchor_count
                                  and r["k"] == k and r["precision"] == "g4" and r["condition"] == right}
                    deltas = [float(np.mean(left_rows[i]["per_capsule_top1"])
                                    - np.mean(right_rows[i]["per_capsule_top1"]))
                              for i in sorted(left_rows)]
                    output.append({
                        "record_type": "paired_delta",
                        "anchor_count": anchor_count,
                        "k": k,
                        "comparison": contrast,
                        "replicates": len(deltas),
                        "mean_top1_delta": round(float(np.mean(deltas)), 6),
                        "mean_top1_delta_percentage_points": round(100 * float(np.mean(deltas)), 3),
                        "ci95_replicate_bootstrap": _bootstrap_ci(
                            deltas,
                            seed if anchor_count == 512 and k == 32 and contrast.endswith("unaligned")
                            else seed + 1 + anchor_count + k + (0 if contrast.endswith("unaligned") else 100),
                            bootstrap,
                        ),
                        "per_replicate_delta": [round(value, 6) for value in deltas],
                    })
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minilm-input", required=True)
    parser.add_argument("--bge-input", required=True)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    parser.add_argument("--output", default=os.path.join(os.path.dirname(__file__), "cross_model_capsule_transfer_agnews_results.jsonl"))
    args = parser.parse_args()
    if args.bootstrap < 100:
        parser.error("--bootstrap must be >=100")

    minilm, minilm_texts = _load_npz(args.minilm_input)
    bge, bge_texts = _load_npz(args.bge_input)
    if minilm_texts != bge_texts:
        raise ValueError("paired model NPZ files do not have identical ordered texts")
    if len(set(minilm_texts)) != EXPECTED_ROWS:
        raise ValueError("expected the exact-unique pinned AG News text pool")

    metadata = {
        "record_type": "metadata",
        "study": "paired MiniLM-to-BGE learned-vector transfer through Holo capsules",
        "pool_rows": EXPECTED_ROWS,
        "dimension": DIMENSION,
        "codebook_size": CODEBOOK_SIZE,
        "anchors": list(ANCHOR_COUNTS),
        "loads": list(LOADS),
        "replicates": 50,
        "capsules_per_replicate_load": 4,
        "formats": {"all_cells": ["g4"], "anchor512_k32_ablation": ["f16", "i4", "g4"]},
        "conditions": list(CONDITIONS),
        "minilm_model": "sentence-transformers/all-MiniLM-L6-v2@1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        "bge_model": "onnx-community/bge-small-en-v1.5-ONNX@4a9a46c7b88fa408e650a571a1800243f26309bd",
        "minilm_input_sha256": _sha256(args.minilm_input),
        "bge_input_sha256": _sha256(args.bge_input),
        "dataset_id": "fancyzhx/ag_news@eb185aade064a813bc0b7f42de02595523103ca4/default/test",
        "dataset_labels_used": False,
        "alignment": "row-vector orthogonal Procrustes; U @ Vt from SVD(A_anchor.T @ B_anchor)",
        "anchor_seed_formula": f"{ANCHOR_SEED_BASE} + {ANCHOR_SEED_STRIDE} * replicate",
        "candidate_seed_formula": f"{CANDIDATE_SEED_BASE} + {CANDIDATE_SEED_STRIDE} * replicate",
        "capsule_seed_formula": f"{CAPSULE_SEED_BASE} + {CAPSULE_SEED_STRIDE} * replicate",
        "role_namespace_seed": ROLE_NAMESPACE_SEED,
        "primary_endpoint": "g4 K=32 anchor=512: procrustes-aligned MiniLM minus unaligned MiniLM refine8 Top-1",
        "primary_bootstrap_seed": args.bootstrap_seed,
        "bootstrap_resamples": args.bootstrap,
        "primary_material_threshold_pp": 5.0,
        "subset_ci_scope": "50 paired replicates with overlapping held-out candidate subsets conditional on the fixed pool",
        "direct_index_assumption": "shared codebook order and fixed role order; exact by construction",
        "procrustes_setup_bytes": DIMENSION * DIMENSION * 4,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    started = time.perf_counter()
    raw: list[dict] = []
    with open(args.output, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(metadata, sort_keys=True) + "\n")
        for replicate in range(50):
            rows = _run_replicate(replicate, minilm, bge, minilm_texts, args.bootstrap_seed)
            raw.extend(rows)
            for row in rows:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
            handle.flush()
            print(json.dumps({"replicates_done": replicate + 1, "total": 50,
                              "cell_rows": len(rows), "elapsed_sec": round(time.perf_counter() - started, 1)}), flush=True)
        summaries = _summarize(raw, args.bootstrap, args.bootstrap_seed)
        for row in summaries:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
        handle.flush()
    print(json.dumps({"complete": True, "cell_rows": len(raw), "summary_rows": len(summaries),
                      "elapsed_sec": round(time.perf_counter() - started, 2),
                      "output": os.path.abspath(args.output)}, indent=2))


if __name__ == "__main__":
    main()
