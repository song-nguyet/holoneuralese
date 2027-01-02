"""Stress rank-32 CCA and Procrustes with deliberately mismatched real anchors.

At each poison rate, E5 partners are cyclically deranged within a nested subset
of Banking77 calibration anchors. Candidate pools stay fixed across methods,
poison rates and actual NTP capsule round-trips.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import HolographicThoughtCapsule, decode_ntp_bytes, encode_ntp_bytes


DIMENSION = 384
CODEBOOK_SIZE = 256
LOADS = (16, 32, 48)
NATIVE_METHODS = (
    "minilm_self",
    "receiver_self",
    "minilm_unaligned",
)
MAP_METHODS = (
    "centered_forward",
    "cca_r32",
)
DATASETS = ("banking77", "sst2", "agnews")
POISON_COUNTS = (0, 26, 51, 102, 205)
POISON_FRACTIONS = {0: 0.0, 26: 26 / 512, 51: 51 / 512, 102: 102 / 512, 205: 205 / 512}
TARGET_INDEX = {"banking77": 0, "sst2": 1, "agnews": 2}
PRIMARY_POISON_COUNT = 102
REPLICATES = 50
CAPSULES_PER_CELL = 4
ROLE_NAMESPACE_SEED = 2026
ANCHOR_SEED_BASE = 23_310_021
ANCHOR_SEED_STRIDE = 1_000_037
POISON_SEED_BASE = 24_310_027
POISON_SEED_STRIDE = 1_000_039
CANDIDATE_SEED_BASE = 25_310_033
CANDIDATE_SEED_STRIDE = 1_048_583
CAPSULE_SEED_BASE = 26_310_039
CAPSULE_SEED_STRIDE = 65_539
BOOTSTRAP_SEED = 20_270_102
SHRINKAGE = 0.05
HEADER_BYTES = 16
EXPECTED_ROWS = {"banking77": 3_080, "sst2": 872, "agnews": 7_600}
EXPECTED_TEXT_HASH = {
    "agnews": "2f39f39861682aa9e1fccdb8f2d1db8f052c10390f357b9db9492bfa5bbeb1a3",
    "sst2": "848a3e3a51745539c1877d5bb52c82532b7b0967d8369374e92bb91dbc0565f6",
    "banking77": "d547f60bc71b26cf0415c6353b2bf552db8cadaac1bbf2b92a2f83cf7c0fa5df",
}


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _ordered_text_hash(texts: list[str]) -> str:
    digest = hashlib.sha256()
    for text in texts:
        encoded = text.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)
    return digest.hexdigest()


def _load_npz(path: str, dataset: str) -> tuple[np.ndarray, list[str]]:
    with np.load(path, allow_pickle=False) as archive:
        if "embeddings" not in archive or "texts" not in archive:
            raise ValueError(f"{path} must contain embeddings and texts")
        vectors = np.asarray(archive["embeddings"], dtype=np.float64)
        raw_texts = np.asarray(archive["texts"])
    expected = EXPECTED_ROWS[dataset]
    if vectors.shape != (expected, DIMENSION) or not np.isfinite(vectors).all():
        raise ValueError(f"unexpected vectors in {path}: {vectors.shape}")
    if raw_texts.ndim != 1 or len(raw_texts) != expected or raw_texts.dtype.kind not in "US":
        raise ValueError(f"unexpected text array in {path}")
    texts = [str(value) for value in raw_texts]
    if len(set(texts)) != expected:
        raise ValueError(f"{dataset} text pool is not exact-unique")
    text_hash = _ordered_text_hash(texts)
    if text_hash != EXPECTED_TEXT_HASH[dataset]:
        raise ValueError(f"{dataset} ordered text hash mismatch: {text_hash}")
    norms = np.linalg.norm(vectors, axis=1)
    if np.any(norms <= 1e-12):
        raise ValueError(f"zero vector in {path}")
    vectors /= norms[:, None]
    return vectors, texts


def _bootstrap_ci(values: list[float], seed: int, n_boot: int) -> list[float]:
    data = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(data), size=(n_boot, len(data)))
    means = data[indices].mean(axis=1)
    return [round(float(np.percentile(means, 2.5)), 6),
            round(float(np.percentile(means, 97.5)), 6)]


def _normalize_rows(values: np.ndarray) -> np.ndarray:
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-15)


def _stable_rotation(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, int]:
    """Orthogonal row-vector Procrustes with deterministic nullspace completion."""
    source_q, source_r = np.linalg.qr(source.T, mode="reduced")
    target_q, target_r = np.linalg.qr(target.T, mode="reduced")
    reduced_cross = source_r @ target_r.T
    left, _singular_values, right_t = np.linalg.svd(reduced_cross, full_matrices=False)
    rotation = source_q @ left @ right_t @ target_q.T
    rank = int(np.linalg.matrix_rank(source.T @ target))
    if source_q.shape[1] < DIMENSION:
        source_full = np.linalg.qr(source_q, mode="complete")[0]
        target_full = np.linalg.qr(target_q, mode="complete")[0]
        rotation += source_full[:, source_q.shape[1]:] @ target_full[:, target_q.shape[1]:].T
    return rotation, rank


def _symmetric_power(matrix: np.ndarray, exponent: float) -> np.ndarray:
    eigenvalues, eigenvectors = np.linalg.eigh((matrix + matrix.T) * 0.5)
    if np.min(eigenvalues) <= 0:
        raise ValueError("regularized covariance is not positive definite")
    return (eigenvectors * np.power(eigenvalues, exponent)[None, :]) @ eigenvectors.T


def _fit_maps(source_anchor: np.ndarray, target_anchor: np.ndarray) -> tuple[dict, int, dict]:
    source_mean = source_anchor.mean(axis=0)
    target_mean = target_anchor.mean(axis=0)
    centered_rotation, centered_rank = _stable_rotation(
        source_anchor - source_mean, target_anchor - target_mean,
    )
    source_centered = source_anchor - source_mean
    target_centered = target_anchor - target_mean
    count = source_anchor.shape[0]
    source_cov = (source_centered.T @ source_centered) / count
    target_cov = (target_centered.T @ target_centered) / count
    cross_cov = (source_centered.T @ target_centered) / count
    source_scale = float(np.trace(source_cov) / DIMENSION)
    target_scale = float(np.trace(target_cov) / DIMENSION)
    source_reg = source_cov + SHRINKAGE * source_scale * np.eye(DIMENSION)
    target_reg = target_cov + SHRINKAGE * target_scale * np.eye(DIMENSION)
    source_inv_sqrt = _symmetric_power(source_reg, -0.5)
    target_inv_sqrt = _symmetric_power(target_reg, -0.5)
    source_white = source_centered @ source_inv_sqrt
    target_white = target_centered @ target_inv_sqrt
    source_q, source_r = np.linalg.qr(source_white.T, mode="reduced")
    target_q, target_r = np.linalg.qr(target_white.T, mode="reduced")
    reduced_cross = (source_r @ target_r.T) / count
    left, reduced_correlations, right_t = np.linalg.svd(reduced_cross, full_matrices=False)
    source_u = source_q @ left
    target_v = target_q @ right_t.T
    if source_q.shape[1] < DIMENSION:
        source_full = np.linalg.qr(source_q, mode="complete")[0]
        target_full = np.linalg.qr(target_q, mode="complete")[0]
        source_u = np.concatenate((source_u, source_full[:, source_q.shape[1]:]), axis=1)
        target_v = np.concatenate((target_v, target_full[:, target_q.shape[1]:]), axis=1)
    canonical_correlations = np.pad(
        reduced_correlations,
        (0, DIMENSION - len(reduced_correlations)),
        mode="constant",
    )
    source_basis = source_inv_sqrt @ source_u
    target_basis = target_inv_sqrt @ target_v
    return ({
        "minilm_centered_forward": (source_mean, centered_rotation, target_mean),
    }, centered_rank, {
        "source_mean": source_mean,
        "target_mean": target_mean,
        "source_cca_basis": source_basis,
        "target_cca_basis": target_basis,
        "canonical_correlations": canonical_correlations,
    })


def _apply_cca(values: np.ndarray, mean: np.ndarray, basis: np.ndarray, rank: int) -> np.ndarray:
    canonical = (values - mean) @ basis[:, :rank]
    padded = np.zeros((len(values), DIMENSION), dtype=np.float64)
    padded[:, :rank] = canonical
    return _normalize_rows(padded)


def _apply_map(values: np.ndarray, fitted: tuple) -> np.ndarray:
    source_mean, matrix, target_mean = fitted
    if source_mean is None:
        mapped = values @ matrix
    else:
        mapped = (values - source_mean) @ matrix + target_mean
    return _normalize_rows(mapped)


def _capsule_cell(
    source_rows: np.ndarray,
    decoder_codebook: np.ndarray,
    global_candidate_indices: np.ndarray,
    texts: list[str],
    selections: list[tuple[np.ndarray, np.ndarray]],
    precision: str,
) -> dict:
    names = [f"c{i}" for i in range(CODEBOOK_SIZE)]
    capsule_scores = []
    direct_scores = []
    frame_sizes = []
    decode_seconds = []
    for selected, weights in selections:
        roles = [f"r{i}" for i in range(len(selected))]
        quantized_query = _normalize_rows(source_rows[selected].astype(np.float16).astype(np.float64))
        direct_scores.append(float(np.mean(
            np.argmax(quantized_query @ decoder_codebook.T, axis=1) == selected
        )))
        capsule = HolographicThoughtCapsule(dim=DIMENSION, namespace_seed=ROLE_NAMESPACE_SEED)
        for index, role in enumerate(roles):
            capsule.write_branch(role, source_rows[int(selected[index])], float(weights[index]))
        frame = encode_ntp_bytes(
            capsule,
            quantize_fp16=(precision == "f16"),
            **({} if precision == "f16" else {"bits": 4 if precision == "i4" else "g4"}),
        )
        received, _metadata = decode_ntp_bytes(frame)
        started = time.perf_counter()
        decoded = received.decode_all_residual(roles, names, decoder_codebook, refine_passes=8)
        decode_seconds.append(time.perf_counter() - started)
        capsule_scores.append(sum(
            decoded[role][0] == names[int(selected[index])]
            for index, role in enumerate(roles)
        ) / len(roles))
        frame_sizes.append(len(frame))

    k = len(selections[0][0])
    text_sizes = []
    for selected, _weights in selections:
        text_sizes.append(HEADER_BYTES + sum(
            2 + len(texts[int(global_candidate_indices[int(index)])].encode("utf-8")) + 1
            for index in selected
        ))
    return {
        "per_capsule_top1": [round(value, 6) for value in capsule_scores],
        "per_capsule_direct_fp16_top1": [round(value, 6) for value in direct_scores],
        "per_capsule_frame_bytes": frame_sizes,
        "mean_decode_ms": round(1000 * float(np.mean(decode_seconds)), 3),
        "direct_index_bytes": HEADER_BYTES + 2 * k,
        "direct_index_top1": 1.0,
        "mean_raw_text_bytes": round(float(np.mean(text_sizes)), 3),
        "direct_text_top1": 1.0,
        "direct_fp16_vector_bytes": HEADER_BYTES + k * (2 * DIMENSION + 1),
    }


def _selections(replicate: int) -> dict[int, list[tuple[np.ndarray, np.ndarray]]]:
    rng = np.random.default_rng(CAPSULE_SEED_BASE + CAPSULE_SEED_STRIDE * replicate)
    result = {}
    for k in LOADS:
        result[k] = []
        for _draw in range(CAPSULES_PER_CELL):
            selected = rng.choice(CODEBOOK_SIZE, k, replace=False)
            weights = rng.uniform(0.5, 1.0, k)
            result[k].append((selected, weights))
    return result


def _poisoned_receiver_anchors(
    receiver_anchors: np.ndarray,
    poison_order: np.ndarray,
    poison_count: int,
) -> np.ndarray:
    corrupted = receiver_anchors.copy()
    if poison_count == 0:
        return corrupted
    poisoned = poison_order[:poison_count]
    donors = np.roll(poisoned, 1)
    corrupted[poisoned] = receiver_anchors[donors]
    return corrupted


def _run_replicate(
    replicate: int,
    pools: dict[tuple[str, str], tuple[np.ndarray, list[str]]],
) -> list[dict]:
    train_minilm, train_texts = pools[("banking77", "minilm")]
    train_receiver, receiver_train_texts = pools[("banking77", "e5")]
    if train_texts != receiver_train_texts:
        raise ValueError("paired Banking77 anchor text order differs")
    anchor_indices = np.random.default_rng(
        ANCHOR_SEED_BASE + ANCHOR_SEED_STRIDE * replicate
    ).permutation(len(train_texts))[:512]
    source_anchor = train_minilm[anchor_indices]
    receiver_anchor = train_receiver[anchor_indices]
    poison_order = np.random.default_rng(
        POISON_SEED_BASE + POISON_SEED_STRIDE * replicate
    ).permutation(512)
    selections = _selections(replicate)
    map_fits = []
    for poison_count in POISON_COUNTS:
        corrupted_receiver = _poisoned_receiver_anchors(
            receiver_anchor, poison_order, poison_count,
        )
        fitted, rank, cca = _fit_maps(source_anchor, corrupted_receiver)
        map_fits.append((poison_count, fitted, rank, cca))
    rows = []

    for target_dataset in DATASETS:
        eval_minilm, eval_texts = pools[(target_dataset, "minilm")]
        eval_receiver, receiver_eval_texts = pools[(target_dataset, "e5")]
        if eval_texts != receiver_eval_texts:
            raise ValueError(f"paired {target_dataset} target text order differs")
        if target_dataset == "banking77":
            candidate_eligible = np.setdiff1d(
                np.arange(len(eval_texts), dtype=np.intp), anchor_indices, assume_unique=False,
            )
        else:
            candidate_eligible = np.arange(len(eval_texts), dtype=np.intp)
        candidate_seed = (CANDIDATE_SEED_BASE + CANDIDATE_SEED_STRIDE * replicate
                          + 1_009 * TARGET_INDEX[target_dataset])
        candidate_indices = np.random.default_rng(candidate_seed).choice(
            candidate_eligible, CODEBOOK_SIZE, replace=False,
        )
        minilm_candidate = eval_minilm[candidate_indices]
        receiver_candidate = eval_receiver[candidate_indices]

        conditions = []
        for method, source_rows, decoder_rows in (
            ("minilm_self", minilm_candidate, minilm_candidate),
            ("receiver_self", receiver_candidate, receiver_candidate),
            ("minilm_unaligned", minilm_candidate, receiver_candidate),
        ):
            conditions.append({
                "method": method,
                "poison_count": None,
                "poison_fraction": None,
                "anchor_rank": None,
                "source_rows": source_rows,
                "decoder_rows": decoder_rows,
            })

        for poison_count, fitted, rank, cca in map_fits:
            forward = _apply_map(minilm_candidate, fitted["minilm_centered_forward"])
            cca_sender = _apply_cca(
                minilm_candidate, cca["source_mean"], cca["source_cca_basis"], 32,
            )
            cca_receiver = _apply_cca(
                receiver_candidate, cca["target_mean"], cca["target_cca_basis"], 32,
            )
            for method, source_rows, decoder_rows in (
                ("centered_forward", forward, receiver_candidate),
                ("cca_r32", cca_sender, cca_receiver),
            ):
                conditions.append({
                    "method": method,
                    "poison_count": poison_count,
                    "poison_fraction": POISON_FRACTIONS[poison_count],
                    "anchor_rank": rank,
                    "source_rows": source_rows,
                    "decoder_rows": decoder_rows,
                })

        for condition in conditions:
            paired_cosine = np.sum(condition["source_rows"] * condition["decoder_rows"], axis=1)
            for k in LOADS:
                result = _capsule_cell(
                    condition["source_rows"], condition["decoder_rows"],
                    candidate_indices, eval_texts, selections[k], "g4",
                )
                rows.append({
                    "record_type": "cell",
                    "dataset": target_dataset,
                    "receiver": "e5",
                    "replicate": replicate,
                    "anchor_count": 0 if condition["poison_count"] is None else 512,
                    "poison_count": condition["poison_count"],
                    "poison_fraction": condition["poison_fraction"],
                    "anchor_rank": condition["anchor_rank"],
                    "k": k,
                    "method": condition["method"],
                    "precision": "g4",
                    "mean_paired_cosine": round(float(np.mean(paired_cosine)), 6),
                    **result,
                })
                if (target_dataset == "banking77" and condition["poison_count"] == PRIMARY_POISON_COUNT
                        and k == 32 and condition["method"] in MAP_METHODS):
                    for precision in ("f16", "i4"):
                        result = _capsule_cell(
                            condition["source_rows"], condition["decoder_rows"],
                            candidate_indices, eval_texts, selections[k], precision,
                        )
                        rows.append({
                            "record_type": "cell",
                            "dataset": target_dataset,
                            "receiver": "e5",
                            "replicate": replicate,
                            "anchor_count": 512,
                            "poison_count": condition["poison_count"],
                            "poison_fraction": condition["poison_fraction"],
                            "anchor_rank": condition["anchor_rank"],
                            "k": k,
                            "method": condition["method"],
                            "precision": precision,
                            "mean_paired_cosine": round(float(np.mean(paired_cosine)), 6),
                            **result,
                        })
    return rows


def _cell_scores(
    raw: list[dict], dataset: str, poison_count: int | None, method: str, k: int,
) -> dict[int, float]:
    cells = {
        row["replicate"]: float(np.mean(row["per_capsule_top1"]))
        for row in raw
        if row["dataset"] == dataset and row["poison_count"] == poison_count
        and row["method"] == method and row["k"] == k and row["precision"] == "g4"
    }
    if set(cells) != set(range(REPLICATES)):
        raise ValueError(f"incomplete cells for {dataset}/poison={poison_count}/{method}/K{k}")
    return cells


def _paired_delta(
    dataset: str,
    comparison: str,
    k: int,
    left: dict[int, float],
    right: dict[int, float],
    bootstrap: int,
    seed: int,
    poison_count: int | None,
    reference_poison_count: int | None = None,
    primary: bool = False,
    secondary: bool = False,
) -> dict:
    if set(left) != set(right) or len(left) != REPLICATES:
        raise ValueError(f"incomplete paired cells for {dataset}/{comparison}")
    deltas = [left[index] - right[index] for index in sorted(left)]
    interval = _bootstrap_ci(deltas, seed, bootstrap)
    return {
        "record_type": "paired_delta",
        "dataset": dataset,
        "receiver": "e5",
        "k": k,
        "precision": "g4",
        "poison_count": poison_count,
        "poison_fraction": None if poison_count is None else POISON_FRACTIONS[poison_count],
        "reference_poison_count": reference_poison_count,
        "comparison": comparison,
        "replicates": len(deltas),
        "mean_top1_delta": round(float(np.mean(deltas)), 6),
        "mean_top1_delta_percentage_points": round(100 * float(np.mean(deltas)), 3),
        "ci95_replicate_bootstrap": interval,
        "ci95_percentage_points": [round(100 * value, 3) for value in interval],
        "per_replicate_delta": [round(value, 6) for value in deltas],
        "positive_replicates": sum(value > 0 for value in deltas),
        "primary": primary,
        "secondary": secondary,
    }


def _summarize(raw: list[dict], bootstrap: int, seed: int) -> list[dict]:
    output = []
    for dataset in DATASETS:
        conditions = [(None, method) for method in NATIVE_METHODS]
        conditions.extend(
            (poison_count, method)
            for poison_count in POISON_COUNTS for method in MAP_METHODS
        )
        for poison_count, method in conditions:
            for k in LOADS:
                precisions = ("g4", "f16", "i4") if (
                    dataset == "banking77" and poison_count == PRIMARY_POISON_COUNT
                    and k == 32 and method in MAP_METHODS
                ) else ("g4",)
                for precision in precisions:
                    cells = [row for row in raw if row["dataset"] == dataset
                             and row["poison_count"] == poison_count
                             and row["method"] == method and row["k"] == k
                             and row["precision"] == precision]
                    if len(cells) != REPLICATES:
                        raise ValueError(f"incomplete cells for {dataset}/{poison_count}/{method}/K{k}/{precision}")
                    replicate_values = [float(np.mean(row["per_capsule_top1"])) for row in cells]
                    direct_values = [float(np.mean(row["per_capsule_direct_fp16_top1"])) for row in cells]
                    output.append({
                        "record_type": "summary",
                        "dataset": dataset,
                        "receiver": "e5",
                        "anchor_count": 0 if poison_count is None else 512,
                        "poison_count": poison_count,
                        "poison_fraction": None if poison_count is None else POISON_FRACTIONS[poison_count],
                        "k": k,
                        "precision": precision,
                        "method": method,
                        "replicates": len(cells),
                        "mean_top1": round(float(np.mean(replicate_values)), 6),
                        "ci95_replicate_bootstrap": _bootstrap_ci(replicate_values, seed, bootstrap),
                        "mean_direct_fp16_top1": round(float(np.mean(direct_values)), 6),
                        "mean_paired_cosine": round(float(np.mean([
                            row["mean_paired_cosine"] for row in cells
                        ])), 6),
                        "mean_frame_bytes": round(float(np.mean([
                            np.mean(row["per_capsule_frame_bytes"]) for row in cells
                        ])), 3),
                        "mean_direct_index_bytes": round(float(np.mean([
                            row["direct_index_bytes"] for row in cells
                        ])), 3),
                        "mean_raw_text_bytes": round(float(np.mean([
                            row["mean_raw_text_bytes"] for row in cells
                        ])), 3),
                        "direct_fp16_vector_bytes": cells[0]["direct_fp16_vector_bytes"],
                        "mean_decode_ms": round(float(np.mean([
                            row["mean_decode_ms"] for row in cells
                        ])), 3),
                    })

    for dataset in DATASETS:
        for poison_count in POISON_COUNTS:
            for k in LOADS:
                primary = dataset == "banking77" and poison_count == PRIMARY_POISON_COUNT and k == 32
                output.append(_paired_delta(
                    dataset, "cca_r32_minus_centered_forward", k,
                    _cell_scores(raw, dataset, poison_count, "cca_r32", k),
                    _cell_scores(raw, dataset, poison_count, "centered_forward", k),
                    bootstrap, seed,
                    poison_count, primary=primary,
                ))
        for k in LOADS:
            output.append(_paired_delta(
                dataset, "cca_r32_poison20_minus_cca_r32_clean", k,
                _cell_scores(raw, dataset, PRIMARY_POISON_COUNT, "cca_r32", k),
                _cell_scores(raw, dataset, 0, "cca_r32", k),
                bootstrap, seed,
                PRIMARY_POISON_COUNT, reference_poison_count=0,
            ))

    output.append(_paired_delta(
        "banking77", "cca_r32_poison20_minus_receiver_self", 32,
        _cell_scores(raw, "banking77", PRIMARY_POISON_COUNT, "cca_r32", 32),
        _cell_scores(raw, "banking77", None, "receiver_self", 32),
        bootstrap, seed, PRIMARY_POISON_COUNT, secondary=True,
    ))
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agnews-minilm", required=True)
    parser.add_argument("--agnews-e5", required=True)
    parser.add_argument("--sst2-minilm", required=True)
    parser.add_argument("--sst2-e5", required=True)
    parser.add_argument("--banking77-minilm", required=True)
    parser.add_argument("--banking77-e5", required=True)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED)
    parser.add_argument("--resume", action="store_true",
                        help="continue after the last complete deterministic replicate")
    parser.add_argument("--output", default=os.path.join(
        os.path.dirname(__file__), "cca_real_anchor_corruption_results.jsonl"))
    args = parser.parse_args()
    if args.bootstrap < 100:
        parser.error("--bootstrap must be >=100")

    paths = {
        ("agnews", "minilm"): args.agnews_minilm,
        ("agnews", "e5"): args.agnews_e5,
        ("sst2", "minilm"): args.sst2_minilm,
        ("sst2", "e5"): args.sst2_e5,
        ("banking77", "minilm"): args.banking77_minilm,
        ("banking77", "e5"): args.banking77_e5,
    }
    pools = {}
    for dataset in DATASETS:
        models = ("minilm", "e5")
        for model in models:
            path = paths[(dataset, model)]
            vectors, texts = _load_npz(path, dataset)
            pools[(dataset, model)] = (vectors, texts)
        if pools[(dataset, "minilm")][1] != pools[(dataset, "e5")][1]:
            raise ValueError(f"paired {dataset} text order differs between MiniLM and E5")
    exact_overlaps = {}
    for left_index, left_dataset in enumerate(DATASETS):
        for right_dataset in DATASETS[left_index + 1:]:
            count = len(set(pools[(left_dataset, "minilm")][1]).intersection(
                pools[(right_dataset, "minilm")][1]
            ))
            exact_overlaps[f"{left_dataset}__{right_dataset}"] = count
            if count:
                raise ValueError(f"exact text overlap between {left_dataset} and {right_dataset}: {count}")

    metadata = {
        "record_type": "metadata",
        "study": "real-embedding anchor-corruption stress test for CCA r32 and Procrustes",
        "protocol_date": "2027-01-02",
        "datasets": {
            "banking77": {
                "dataset_id": "PolyAI/banking77@1846984189f2bc0ac51c6fc3a600fa9e1714e0c6/default/test",
                "rows": 3080, "ordered_text_sha256": EXPECTED_TEXT_HASH["banking77"],
                "dataset_response_sha256": "71639440ceab80dffd23ac884ea997563b7eee1354220c1200d0465ea19741b0",
                "labels_used": False,
            },
            "sst2": {
                "dataset_id": "nyu-mll/glue@bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/sst2/validation",
                "rows": 872, "ordered_text_sha256": EXPECTED_TEXT_HASH["sst2"],
                "dataset_response_sha256": "72d57f87db8f004856ab23a8d43f04036b74faa290b1668a4b6f8268765251a8",
                "labels_used": False,
            },
            "agnews": {
                "dataset_id": "fancyzhx/ag_news@eb185aade064a813bc0b7f42de02595523103ca4/default/test",
                "rows": 7600, "ordered_text_sha256": EXPECTED_TEXT_HASH["agnews"],
                "labels_used": False,
            },
        },
        "models": {
            "minilm": "sentence-transformers/all-MiniLM-L6-v2@1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
            "e5": "intfloat/e5-small-v2@ffb93f3bd4047442299a41ebb6fa998a38507c52",
        },
        "input_npz_sha256": {f"{dataset}_{model}": _sha256(path)
                             for (dataset, model), path in paths.items()},
        "calibration_domain": "banking77",
        "evaluation_domains": list(DATASETS),
        "pairwise_exact_text_overlap": exact_overlaps,
        "dimension": DIMENSION,
        "codebook_size": CODEBOOK_SIZE,
        "anchor_count": 512,
        "poison_counts": list(POISON_COUNTS),
        "poison_fractions": {str(count): POISON_FRACTIONS[count] for count in POISON_COUNTS},
        "poison_operation": "within each replicate, one random order of 512 positions; for each n, first n positions form a nested set and E5 rows are cyclically shifted within that set, a derangement preserving the poisoned subset multiset",
        "primary_poison_count": PRIMARY_POISON_COUNT,
        "loads": list(LOADS),
        "replicates": REPLICATES,
        "capsules_per_replicate_load": CAPSULES_PER_CELL,
        "native_methods": list(NATIVE_METHODS),
        "mapped_methods": list(MAP_METHODS),
        "cca_regularization": f"cov + {SHRINKAGE} * trace(cov)/dimension * I",
        "cca_basis": "SVD of Cx_reg^-1/2 @ Cxy @ Cy_reg^-1/2; sender X uses Cx_reg^-1/2 @ U and receiver Y uses Cy_reg^-1/2 @ V; retain first r, zero-pad to d=384, then L2-normalize",
        "cca_svd": "QR-reduce whitened paired anchor matrices, SVD their reduced cross-product, and pair deterministic QR nullspace complements when anchor count is below dimension",
        "cca_rank": 32,
        "cca_rank_scope": "fixed at 32 from earlier studies; no poison-rate or target candidate outcome selects rank",
        "full_grid_precision": ["g4"],
        "primary_cell_extra_precision": ["f16", "i4"],
        "forward_map": "source_forward = normalize((A_candidate - mean_A) @ R_centered + mean_B)",
        "map_fit_scope": "512 Banking77 MiniLM anchors paired with E5; at each poison rate only the E5 partners for the defined subset are cyclically deranged",
        "candidate_selection": "target candidates are fixed across poison rates/methods; Banking77 candidates exclude all 512 calibration rows, while other pools have zero exact overlap with the full Banking77 pool",
        "primary_endpoint": "Banking77/E5/K=32/g4/102 poisoned pairs: cca_r32 minus centered-forward capsule refine8 Top-1",
        "primary_material_threshold_pp": 5.0,
        "secondary_noninferiority_margin_pp": -5.0,
        "bootstrap_seed": args.bootstrap_seed,
        "bootstrap_resamples": args.bootstrap,
        "anchor_seed_formula": f"{ANCHOR_SEED_BASE} + {ANCHOR_SEED_STRIDE} * replicate",
        "poison_order_seed_formula": f"{POISON_SEED_BASE} + {POISON_SEED_STRIDE} * replicate",
        "candidate_seed_formula": f"{CANDIDATE_SEED_BASE} + {CANDIDATE_SEED_STRIDE} * replicate + 1009 * target_index",
        "capsule_seed_formula": f"{CAPSULE_SEED_BASE} + {CAPSULE_SEED_STRIDE} * replicate",
        "role_namespace_seed": ROLE_NAMESPACE_SEED,
        "subset_ci_scope": "50 paired replicates conditional on each fixed target pool; candidate subsets overlap across replicates",
        "planned_cell_rows": 6_050,
        "planned_summary_rows": 121,
        "planned_paired_contrast_rows": 55,
        "map_setup_bytes": 2 * DIMENSION * DIMENSION * 4 + 2 * DIMENSION * 4,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    raw = []
    start_replicate = 0
    if args.resume and os.path.exists(args.output):
        with open(args.output, "r", encoding="utf-8") as source:
            existing = [json.loads(line) for line in source if line.strip()]
        if not existing or existing[0] != metadata:
            raise ValueError("resume metadata differs from the current pinned inputs/protocol")
        saved_cells = [row for row in existing[1:] if row.get("record_type") == "cell"]
        counts = {}
        for row in saved_cells:
            counts[row["replicate"]] = counts.get(row["replicate"], 0) + 1
        expected_cells_per_replicate = 121
        while start_replicate < REPLICATES and counts.get(start_replicate, 0) == expected_cells_per_replicate:
            start_replicate += 1
        raw = [row for row in saved_cells if row["replicate"] < start_replicate]
    started = time.perf_counter()
    with open(args.output, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(metadata, sort_keys=True) + "\n")
        for row in raw:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
        for replicate in range(start_replicate, REPLICATES):
            rows = _run_replicate(replicate, pools)
            raw.extend(rows)
            for row in rows:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
            handle.flush()
            print(json.dumps({
                "replicates_done": replicate + 1,
                "replicates_total": REPLICATES,
                "cell_rows_written": len(raw),
                "elapsed_sec": round(time.perf_counter() - started, 1),
            }), flush=True)
        summaries = _summarize(raw, args.bootstrap, args.bootstrap_seed)
        for row in summaries:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
        handle.flush()
    print(json.dumps({
        "complete": True,
        "cell_rows": len(raw),
        "analysis_rows": len(summaries),
        "elapsed_sec": round(time.perf_counter() - started, 2),
        "output": os.path.abspath(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
