"""Export pinned E5-small-v2 embeddings for an existing paired text pool.

The source NPZ supplies the ordered raw texts. E5 receives the documented
query: prefix for symmetric sentence retrieval. Raw texts and vectors remain
local; only aggregate hashes and benchmark metrics are published.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from export_minilm_stsb_test_embeddings import (
    ORT_AAR_SHA256,
    ORT_VERSION,
    _download,
    _ensure_ort,
    _sha256,
    _tokenize_texts,
    _write_token_groups,
    shutil_which,
)


MODEL_ID = "intfloat/e5-small-v2"
MODEL_REVISION = "ffb93f3bd4047442299a41ebb6fa998a38507c52"
MODEL_ONNX_SHA256 = "4b8205be2a3c5fc53c6534d76a2012064f7309c162b806f2889c6ec8ec4fdcba"
MODEL_ONNX_SIZE = 133_093_468
VOCAB_SHA256 = "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3"
VOCAB_SIZE = 231_508
TOKENIZER_CONFIG_SHA256 = "ae83fa6ca0333117ff12606020af925d648667ef70d92ff7f27d781ba0ca4544"
POOLING_CONFIG_SHA256 = "987f7a67a38fa564c849bb5d277c52ab9088a84368fc0be31a354125aebb12a0"
EXPECTED_DIMENSION = 384


def _ordered_text_hash(texts: list[str]) -> str:
    digest = hashlib.sha256()
    for text in texts:
        encoded = text.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)
    return digest.hexdigest()


def _read_vectors(path: Path) -> np.ndarray:
    with path.open("rb") as source:
        header = source.read(8)
        if len(header) != 8:
            raise RuntimeError(f"truncated ONNX output: {path}")
        count, dimension = struct.unpack("<II", header)
        values = np.frombuffer(source.read(), dtype="<f4")
    if values.size != count * dimension or dimension != EXPECTED_DIMENSION:
        raise RuntimeError(f"unexpected ONNX output shape: {(count, dimension)}")
    return values.reshape(count, dimension).copy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="paired source NPZ with embeddings and raw texts")
    parser.add_argument("--output", required=True)
    parser.add_argument("--expected-rows", required=True, type=int)
    parser.add_argument("--expected-text-sha256", required=True)
    parser.add_argument("--work-dir", default=os.path.join(tempfile.gettempdir(), "holoneuralese-e5-paired"))
    args = parser.parse_args()
    if os.uname().machine not in {"aarch64", "arm64"}:
        raise RuntimeError("the pinned ONNX Runtime AAR runner is for Android ARM64")
    if shutil_which("clang++") is None:
        raise RuntimeError("clang++ is required; install it with pkg install clang")

    source_npz = Path(args.input)
    with np.load(source_npz, allow_pickle=False) as archive:
        if "texts" not in archive:
            raise RuntimeError("source NPZ has no texts array")
        raw_texts = np.asarray(archive["texts"])
    if raw_texts.ndim != 1 or raw_texts.dtype.kind not in "US":
        raise RuntimeError("texts must be a one-dimensional Unicode array")
    texts = [str(value) for value in raw_texts]
    if len(texts) != args.expected_rows:
        raise RuntimeError(f"expected {args.expected_rows} rows, found {len(texts)}")
    if len(set(texts)) != len(texts):
        raise RuntimeError("paired text pool is not unique")
    text_hash = _ordered_text_hash(texts)
    if text_hash != args.expected_text_sha256:
        raise RuntimeError(f"ordered text hash mismatch: {text_hash}")

    work = Path(args.work_dir)
    downloads = work / "downloads"
    model_path = downloads / "model.onnx"
    vocab_path = downloads / "vocab.txt"
    tokenizer_config_path = downloads / "tokenizer_config.json"
    pooling_config_path = downloads / "1_Pooling" / "config.json"
    model_base = f"https://huggingface.co/{MODEL_ID}/resolve/{MODEL_REVISION}"
    _download(f"{model_base}/model.onnx", model_path, MODEL_ONNX_SHA256, MODEL_ONNX_SIZE)
    _download(f"{model_base}/vocab.txt", vocab_path, VOCAB_SHA256, VOCAB_SIZE)
    _download(f"{model_base}/tokenizer_config.json", tokenizer_config_path, TOKENIZER_CONFIG_SHA256)
    _download(f"{model_base}/1_Pooling/config.json", pooling_config_path, POOLING_CONFIG_SHA256)
    tokenizer_config = json.loads(tokenizer_config_path.read_text(encoding="utf-8"))
    pooling_config = json.loads(pooling_config_path.read_text(encoding="utf-8"))
    if tokenizer_config.get("tokenizer_class") != "BertTokenizer" or not tokenizer_config.get("do_lower_case"):
        raise RuntimeError("pinned E5 tokenizer config differs from the registered BERT tokenizer")
    if not pooling_config.get("pooling_mode_mean_tokens") or pooling_config.get("pooling_mode_cls_token"):
        raise RuntimeError("pinned E5 pooling config is not attention-mask mean pooling")

    runtime_root = work / "onnxruntime"
    aar_path = downloads / f"onnxruntime-android-{ORT_VERSION}.aar"
    include_dir, lib_dir = _ensure_ort(aar_path, runtime_root)
    runner_source = Path(__file__).with_name("android_minilm_onnx_runner.cpp")
    runner = work / "android_onnx_embedding_runner"
    subprocess.run([
        "clang++", "-std=c++17", "-O2", "-I" + str(include_dir), str(runner_source),
        "-L" + str(lib_dir), "-Wl,-rpath," + str(lib_dir),
        "-lonnxruntime", "-landroid", "-llog", "-o", str(runner),
    ], check=True)

    query_texts = [f"query: {text}" for text in texts]
    batches, max_tokens, mean_tokens = _write_token_groups(
        query_texts, vocab_path, work, "e5_paired_pool", "query",
    )
    vectors = np.empty((len(texts), EXPECTED_DIMENSION), dtype="<f4")
    for batch_number, (tokens_path, indices, padded_length) in enumerate(batches):
        output_path = work / f"e5_embeddings_{padded_length}.bin"
        subprocess.run([str(runner), str(model_path), str(tokens_path), str(output_path), "mean"], check=True)
        batch_vectors = _read_vectors(output_path)
        if len(batch_vectors) != len(indices):
            raise RuntimeError("ONNX runner returned wrong row count")
        vectors[np.asarray(indices, dtype=np.intp)] = batch_vectors
        print(json.dumps({"padding_group": padded_length, "rows_done": len(indices),
                          "groups_done": batch_number + 1, "groups_total": len(batches)}), flush=True)

    if not np.isfinite(vectors).all() or not np.allclose(
        np.linalg.norm(vectors, axis=1), 1.0, atol=2e-5
    ):
        raise RuntimeError("E5 output contains invalid or non-normalized vectors")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, embeddings=vectors, texts=np.asarray(texts, dtype=np.str_))
    print(json.dumps({
        "complete": True,
        "output": str(output),
        "embedding_shape": list(vectors.shape),
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "model_onnx_sha256": _sha256(model_path),
        "model_onnx_size": model_path.stat().st_size,
        "vocab_sha256": _sha256(vocab_path),
        "tokenizer_config_sha256": _sha256(tokenizer_config_path),
        "pooling_config_sha256": _sha256(pooling_config_path),
        "pooling": "attention-mask mean then L2 normalization",
        "input_prefix": "query: ",
        "source_npz_sha256": _sha256(source_npz),
        "ordered_text_pool_sha256": text_hash,
        "pool_rows": len(texts),
        "runtime": f"onnxruntime-android {ORT_VERSION} C++ API / arm64-v8a",
        "runtime_aar_sha256": _sha256(aar_path),
        "sequence_length": max_tokens,
        "mean_token_count_including_specials": round(mean_tokens, 3),
        "padding_buckets": [length for _, _, length in batches],
        "labels_used": False,
    }, indent=2))


if __name__ == "__main__":
    main()

