"""Leave-one-domain-out test of balanced multi-domain rank-32 CCA anchors.

Each fold fits adapters on one source domain, the other source domain, or a
balanced mixture of both. Maps are frozen before projecting candidates from the
third domain and decoding them after an actual NTP wire round-trip.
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
BASELINE_METHODS = (
    "minilm_self",
    "receiver_self",
    "minilm_unaligned",
)
MAP_METHODS = (
    "centered_forward",
    "cca_r32",
)
DATASETS = ("banking77", "sst2", "agnews")
FOLDS = (
    ("sst2", ("banking77", "agnews")),
    ("agnews", ("banking77", "sst2")),
    ("banking77", ("sst2", "agnews")),
)
REPLICATES = 50
CAPSULES_PER_CELL = 4
ROLE_NAMESPACE_SEED = 2026
ANCHOR_SEED_BASE = 20_310_011
ANCHOR_SEED_STRIDE = 1_000_033
CANDIDATE_SEED_BASE = 21_310_013
CANDIDATE_SEED_STRIDE = 1_048_583
CAPSULE_SEED_BASE = 22_310_017
CAPSULE_SEED_STRIDE = 65_537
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


def _anchor_indices(
    replicate: int, fold_index: int, regime_index: int, dataset: str, count: int,
    pool_length: int,
) -> np.ndarray:
    dataset_index = DATASETS.index(dataset)
    seed = (ANCHOR_SEED_BASE + ANCHOR_SEED_STRIDE * replicate
            + 1_009 * fold_index + 97 * regime_index + 13 * dataset_index)
    return np.random.default_rng(seed).permutation(pool_length)[:count]


def _run_fold_replicate(
    replicate: int,
    fold_index: int,
    target_dataset: str,
    source_domains: tuple[str, str],
    pools: dict[tuple[str, str], tuple[np.ndarray, list[str]]],
) -> list[dict]:
    target_minilm, target_texts = pools[(target_dataset, "minilm")]
    target_receiver, receiver_texts = pools[(target_dataset, "e5")]
    if target_texts != receiver_texts:
        raise ValueError(f"paired target texts differ for {target_dataset}")
    candidate_seed = CANDIDATE_SEED_BASE + CANDIDATE_SEED_STRIDE * replicate + 1_009 * fold_index
    candidate_indices = np.random.default_rng(candidate_seed).choice(
        len(target_texts), CODEBOOK_SIZE, replace=False,
    )
    minilm_candidate = target_minilm[candidate_indices]
    receiver_candidate = target_receiver[candidate_indices]
    selections = _selections(replicate)

    conditions = []
    for method, source_rows, decoder_rows in (
        ("minilm_self", minilm_candidate, minilm_candidate),
        ("receiver_self", receiver_candidate, receiver_candidate),
        ("minilm_unaligned", minilm_candidate, receiver_candidate),
    ):
        conditions.append({
            "fit_regime": "native_baselines",
            "method": method,
            "training_domains": [],
            "anchor_allocation": {},
            "anchor_count": 0,
            "anchor_rank": None,
            "source_rows": source_rows,
            "decoder_rows": decoder_rows,
        })

    regimes = (
        (f"single_{source_domains[0]}", {source_domains[0]: 512}),
        (f"single_{source_domains[1]}", {source_domains[1]: 512}),
        ("balanced_mix", {source_domains[0]: 256, source_domains[1]: 256}),
    )
    for regime_index, (regime_name, allocation) in enumerate(regimes):
        anchor_minilm = []
        anchor_receiver = []
        training_domains = list(allocation)
        for dataset in training_domains:
            train_minilm, train_texts = pools[(dataset, "minilm")]
            train_receiver, receiver_train_texts = pools[(dataset, "e5")]
            if train_texts != receiver_train_texts:
                raise ValueError(f"paired training texts differ for {dataset}")
            indices = _anchor_indices(
                replicate, fold_index, regime_index, dataset, allocation[dataset], len(train_texts),
            )
            anchor_minilm.append(train_minilm[indices])
            anchor_receiver.append(train_receiver[indices])
        fitted, rank, cca = _fit_maps(
            np.concatenate(anchor_minilm, axis=0),
            np.concatenate(anchor_receiver, axis=0),
        )
        forward = _apply_map(minilm_candidate, fitted["minilm_centered_forward"])
        cca_sender = _apply_cca(
            minilm_candidate, cca["source_mean"], cca["source_cca_basis"], 32,
        )
        cca_receiver = _apply_cca(
            receiver_candidate, cca["target_mean"], cca["target_cca_basis"], 32,
        )
        conditions.extend((
            {
                "fit_regime": regime_name,
                "method": "centered_forward",
                "training_domains": training_domains,
                "anchor_allocation": allocation,
                "anchor_count": 512,
                "anchor_rank": rank,
                "source_rows": forward,
                "decoder_rows": receiver_candidate,
            },
            {
                "fit_regime": regime_name,
                "method": "cca_r32",
                "training_domains": training_domains,
                "anchor_allocation": allocation,
                "anchor_count": 512,
                "anchor_rank": rank,
                "source_rows": cca_sender,
                "decoder_rows": cca_receiver,
            },
        ))

    rows = []
    for condition in conditions:
        paired_cosine = np.sum(condition["source_rows"] * condition["decoder_rows"], axis=1)
        for k in LOADS:
            result = _capsule_cell(
                condition["source_rows"], condition["decoder_rows"],
                candidate_indices, target_texts, selections[k], "g4",
            )
            rows.append({
                "record_type": "cell",
                "target_dataset": target_dataset,
                "fold_index": fold_index,
                "source_domains": list(source_domains),
                "receiver": "e5",
                "replicate": replicate,
                "fit_regime": condition["fit_regime"],
                "training_domains": condition["training_domains"],
                "anchor_allocation": condition["anchor_allocation"],
                "anchor_count": condition["anchor_count"],
                "anchor_rank": condition["anchor_rank"],
                "k": k,
                "method": condition["method"],
                "precision": "g4",
                "mean_paired_cosine": round(float(np.mean(paired_cosine)), 6),
                **result,
            })

    if target_dataset == "sst2":
        for condition in conditions:
            result = _capsule_cell(
                condition["source_rows"], condition["decoder_rows"],
                candidate_indices, target_texts, selections[32], "f16",
            )
            rows.append({
                "record_type": "cell",
                "target_dataset": target_dataset,
                "fold_index": fold_index,
                "source_domains": list(source_domains),
                "receiver": "e5",
                "replicate": replicate,
                "fit_regime": condition["fit_regime"],
                "training_domains": condition["training_domains"],
                "anchor_allocation": condition["anchor_allocation"],
                "anchor_count": condition["anchor_count"],
                "anchor_rank": condition["anchor_rank"],
                "k": 32,
                "method": condition["method"],
                "precision": "f16",
                "mean_paired_cosine": round(float(np.mean(
                    np.sum(condition["source_rows"] * condition["decoder_rows"], axis=1)
                )), 6),
                **result,
            })
            result = _capsule_cell(
                condition["source_rows"], condition["decoder_rows"],
                candidate_indices, target_texts, selections[32], "i4",
            )
            rows.append({
                "record_type": "cell",
                "target_dataset": target_dataset,
                "fold_index": fold_index,
                "source_domains": list(source_domains),
                "receiver": "e5",
                "replicate": replicate,
                "fit_regime": condition["fit_regime"],
                "training_domains": condition["training_domains"],
                "anchor_allocation": condition["anchor_allocation"],
                "anchor_count": condition["anchor_count"],
                "anchor_rank": condition["anchor_rank"],
                "k": 32,
                "method": condition["method"],
                "precision": "i4",
                "mean_paired_cosine": round(float(np.mean(
                    np.sum(condition["source_rows"] * condition["decoder_rows"], axis=1)
                )), 6),
                **result,
            })
    return rows


def _cell_scores(
    raw: list[dict], target: str, fit_regime: str, method: str, k: int,
) -> dict[int, float]:
    cells = {
        row["replicate"]: float(np.mean(row["per_capsule_top1"]))
        for row in raw
        if row["target_dataset"] == target and row["fit_regime"] == fit_regime
        and row["method"] == method and row["k"] == k and row["precision"] == "g4"
    }
    if set(cells) != set(range(REPLICATES)):
        raise ValueError(f"incomplete cells for {target}/{fit_regime}/{method}/K{k}")
    return cells


def _paired_delta(
    comparison: str,
    target: str,
    fold_index: int,
    k: int,
    left: dict[int, float],
    right: dict[int, float],
    bootstrap: int,
    seed: int,
    primary: bool = False,
    secondary: bool = False,
    fit_regime: str | None = None,
) -> dict:
    if set(left) != set(right) or len(left) != REPLICATES:
        raise ValueError(f"incomplete paired cells for {target}/{comparison}")
    deltas = [left[index] - right[index] for index in sorted(left)]
    interval = _bootstrap_ci(deltas, seed, bootstrap)
    return {
        "record_type": "paired_delta",
        "target_dataset": target,
        "fold_index": fold_index,
        "fit_regime": fit_regime,
        "receiver": "e5",
        "k": k,
        "precision": "g4",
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
    for fold_index, (target, source_domains) in enumerate(FOLDS):
        regimes = (
            (f"single_{source_domains[0]}", {source_domains[0]: 512}, 0),
            (f"single_{source_domains[1]}", {source_domains[1]: 512}, 1),
            ("balanced_mix", {source_domains[0]: 256, source_domains[1]: 256}, 2),
        )
        conditions = [
            ("native_baselines", method, [], {}, 0)
            for method in BASELINE_METHODS
        ]
        conditions.extend(
            (regime, method, list(allocation), allocation, 512)
            for regime, allocation, _regime_index in regimes
            for method in MAP_METHODS
        )
        for k in LOADS:
            precisions = ("g4", "f16", "i4") if target == "sst2" and k == 32 else ("g4",)
            for precision in precisions:
                for condition_index, (regime, method, training_domains, allocation, anchor_count) in enumerate(conditions):
                    cells = [row for row in raw if row["target_dataset"] == target
                             and row["fit_regime"] == regime and row["method"] == method
                             and row["k"] == k and row["precision"] == precision]
                    if len(cells) != REPLICATES:
                        raise ValueError(f"incomplete summary cells for {target}/{regime}/{method}/K{k}/{precision}")
                    replicate_values = [float(np.mean(row["per_capsule_top1"])) for row in cells]
                    direct_values = [float(np.mean(row["per_capsule_direct_fp16_top1"])) for row in cells]
                    output.append({
                        "record_type": "summary",
                        "target_dataset": target,
                        "fold_index": fold_index,
                        "source_domains": list(source_domains),
                        "fit_regime": regime,
                        "training_domains": training_domains,
                        "anchor_allocation": allocation,
                        "anchor_count": anchor_count,
                        "receiver": "e5",
                        "k": k,
                        "precision": precision,
                        "method": method,
                        "replicates": len(cells),
                        "mean_top1": round(float(np.mean(replicate_values)), 6),
                        "ci95_replicate_bootstrap": _bootstrap_ci(
                            replicate_values,
                            seed + 10_000 * fold_index + k + condition_index
                            + (100_000 if precision == "f16" else 200_000 if precision == "i4" else 0),
                            bootstrap,
                        ),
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

        for k in LOADS:
            for regime, _allocation, _regime_index in regimes:
                output.append(_paired_delta(
                    "cca_r32_minus_centered_forward", target, fold_index, k,
                    _cell_scores(raw, target, regime, "cca_r32", k),
                    _cell_scores(raw, target, regime, "centered_forward", k),
                    bootstrap, seed + 10_000 * fold_index + k,
                    fit_regime=regime,
                ))
            output.append(_paired_delta(
                "balanced_cca_r32_minus_single_source_a_cca_r32", target, fold_index, k,
                _cell_scores(raw, target, "balanced_mix", "cca_r32", k),
                _cell_scores(raw, target, f"single_{source_domains[0]}", "cca_r32", k),
                bootstrap, seed + 20_000 + 10_000 * fold_index + k,
                fit_regime="balanced_mix",
            ))
            output.append(_paired_delta(
                "balanced_cca_r32_minus_single_source_b_cca_r32", target, fold_index, k,
                _cell_scores(raw, target, "balanced_mix", "cca_r32", k),
                _cell_scores(raw, target, f"single_{source_domains[1]}", "cca_r32", k),
                bootstrap, seed + 30_000 + 10_000 * fold_index + k,
                fit_regime="balanced_mix",
            ))

        if target == "sst2":
            pooled = _cell_scores(raw, target, "balanced_mix", "cca_r32", 32)
            single_a = _cell_scores(raw, target, f"single_{source_domains[0]}", "cca_r32", 32)
            single_b = _cell_scores(raw, target, f"single_{source_domains[1]}", "cca_r32", 32)
            mean_single = {index: 0.5 * (single_a[index] + single_b[index]) for index in pooled}
            output.append(_paired_delta(
                "balanced_cca_r32_minus_mean_single_source_cca_r32", target, fold_index, 32,
                pooled, mean_single, bootstrap, seed, primary=True, fit_regime="balanced_mix",
            ))
            output.append(_paired_delta(
                "balanced_cca_r32_minus_receiver_self", target, fold_index, 32,
                pooled, _cell_scores(raw, target, "native_baselines", "receiver_self", 32),
                bootstrap, seed + 1, secondary=True, fit_regime="balanced_mix",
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
        os.path.dirname(__file__), "cca_balanced_multidomain_lodo_results.jsonl"))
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
            raise ValueError(f"paired {dataset} texts differ for MiniLM and E5")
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
        "study": "balanced two-domain rank-32 CCA leave-one-domain-out transfer for Holo capsules",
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
        "folds": [
            {"fold_index": index, "target_domain": target, "source_domains": list(sources)}
            for index, (target, sources) in enumerate(FOLDS)
        ],
        "pairwise_exact_text_overlap": exact_overlaps,
        "dimension": DIMENSION,
        "codebook_size": CODEBOOK_SIZE,
        "anchor_total": 512,
        "anchor_regimes": {
            "single_source_a": 512,
            "single_source_b": 512,
            "balanced_mix": "256 from each of the two source domains",
        },
        "loads": list(LOADS),
        "replicates": REPLICATES,
        "capsules_per_replicate_load": CAPSULES_PER_CELL,
        "baseline_methods": list(BASELINE_METHODS),
        "map_methods": list(MAP_METHODS),
        "cca_regularization": f"cov + {SHRINKAGE} * trace(cov)/dimension * I",
        "cca_basis": "SVD of Cx_reg^-1/2 @ Cxy @ Cy_reg^-1/2; sender X uses Cx_reg^-1/2 @ U and receiver Y uses Cy_reg^-1/2 @ V; retain first r, zero-pad to d=384, then L2-normalize",
        "cca_svd": "QR-reduce whitened paired anchor matrices, SVD their reduced cross-product, and pair deterministic QR nullspace complements when anchor count is below dimension",
        "cca_rank": 32,
        "cca_rank_scope": "fixed in advance from prior work; no held-out target rows or labels select rank",
        "full_grid_precision": ["g4"],
        "primary_cell_extra_precision": ["f16", "i4"],
        "forward_map": "source_forward = normalize((A_candidate - mean_A) @ R_centered + mean_B)",
        "map_fit_scope": "Each fold uses either 512 anchors from one source domain or 256 anchors from each of two source domains; the held-out target domain is never used for fitting",
        "candidate_selection": "256 candidates from the full held-out target pool; exact cross-domain text intersections are asserted to be zero",
        "primary_endpoint": "SST-2/E5/K=32/g4 balanced_mix CCA r32 minus arithmetic mean of the two single-source CCA r32 Top-1 scores",
        "primary_material_threshold_pp": 5.0,
        "secondary_noninferiority_margin_pp": -5.0,
        "bootstrap_seed": args.bootstrap_seed,
        "bootstrap_resamples": args.bootstrap,
        "anchor_seed_formula": f"{ANCHOR_SEED_BASE} + {ANCHOR_SEED_STRIDE}*replicate + 1009*fold_index + 97*regime_index + 13*dataset_index",
        "candidate_seed_formula": f"{CANDIDATE_SEED_BASE} + {CANDIDATE_SEED_STRIDE}*replicate + 1009*fold_index",
        "capsule_seed_formula": f"{CAPSULE_SEED_BASE} + {CAPSULE_SEED_STRIDE} * replicate",
        "role_namespace_seed": ROLE_NAMESPACE_SEED,
        "subset_ci_scope": "50 paired replicates conditional on each fixed held-out target pool; candidate subsets overlap across replicates",
        "planned_cell_rows": 4_950,
        "planned_summary_rows": 99,
        "planned_paired_contrast_rows": 47,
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
        expected_cells_per_replicate = 99
        while start_replicate < REPLICATES and counts.get(start_replicate, 0) == expected_cells_per_replicate:
            start_replicate += 1
        raw = [row for row in saved_cells if row["replicate"] < start_replicate]
    started = time.perf_counter()
    with open(args.output, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(metadata, sort_keys=True) + "\n")
        for row in raw:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
        for replicate in range(start_replicate, REPLICATES):
            for fold_index, (target_dataset, source_domains) in enumerate(FOLDS):
                rows = _run_fold_replicate(
                    replicate, fold_index, target_dataset, source_domains, pools,
                )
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
