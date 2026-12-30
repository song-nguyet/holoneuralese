"""Export pinned BGE-small CLS embeddings for the registered AG News pool.

Reads the text-only pool from the pinned local MiniLM/AG News NPZ, verifies its
hash and order, downloads pinned BGE ONNX/tokenizer files plus ONNX Runtime,
and writes local normalized embeddings. Texts and vectors are not committed.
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


MODEL_ID = "onnx-community/bge-small-en-v1.5-ONNX"
MODEL_REVISION = "4a9a46c7b88fa408e650a571a1800243f26309bd"
MODEL_ONNX_SHA256 = "a2825cd804c4c2d144c517f493370170f871db75975bee55014cfc6eb358c857"
MODEL_ONNX_SIZE = 106_880
MODEL_DATA_SHA256 = "aa8184d029db68ff515cc5254a2d5e57ec2a3a89c7479b14c61e0df19ea4006a"
MODEL_DATA_SIZE = 132_848_640
VOCAB_SHA256 = "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3"
VOCAB_SIZE = 231_508
SOURCE_NPZ_SHA256 = "4649d3a0e492578fa78c809bcaee5e3aea0cabb9c39886f77415de142be8650f"
TEXT_POOL_SHA256 = "2f39f39861682aa9e1fccdb8f2d1db8f052c10390f357b9db9492bfa5bbeb1a3"
EXPECTED_ROWS = 7_600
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
            raise RuntimeError(f"truncated embedding output: {path}")
        count, dimension = struct.unpack("<II", header)
        values = np.frombuffer(source.read(), dtype="<f4")
    if values.size != count * dimension:
        raise RuntimeError(f"embedding output size mismatch: {path}")
    if dimension != EXPECTED_DIMENSION:
        raise RuntimeError(f"expected d={EXPECTED_DIMENSION}, got d={dimension}")
    return values.reshape(count, dimension).copy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=os.path.join(tempfile.gettempdir(), "minilm_agnews_test_embeddings.npz"))
    parser.add_argument("--output", default=os.path.join(tempfile.gettempdir(), "bge_agnews_test_embeddings.npz"))
    parser.add_argument("--work-dir", default=os.path.join(tempfile.gettempdir(), "holoneuralese-bge-agnews"))
    args = parser.parse_args()
    if os.uname().machine not in {"aarch64", "arm64"}:
        raise RuntimeError("the pinned ONNX Runtime AAR runner is for Android ARM64")
    if shutil_which("clang++") is None:
        raise RuntimeError("clang++ is required; install it with pkg install clang")

    source_npz = Path(args.input)
    source_sha = _sha256(source_npz)
    if source_sha != SOURCE_NPZ_SHA256:
        raise RuntimeError(f"source NPZ hash mismatch: {source_sha}")
    with np.load(source_npz, allow_pickle=False) as archive:
        if "texts" not in archive:
            raise RuntimeError("source NPZ has no text pool")
        raw_texts = np.asarray(archive["texts"])
    if raw_texts.ndim != 1 or raw_texts.dtype.kind not in "US":
        raise RuntimeError("source text pool must be a one-dimensional Unicode array")
    texts = [str(value) for value in raw_texts]
    if len(texts) != EXPECTED_ROWS:
        raise RuntimeError(f"expected {EXPECTED_ROWS} text rows, got {len(texts)}")
    text_hash = _ordered_text_hash(texts)
    if text_hash != TEXT_POOL_SHA256:
        raise RuntimeError(f"ordered text pool hash mismatch: {text_hash}")

    work = Path(args.work_dir)
    downloads = work / "downloads"
    model_dir = downloads / "onnx"
    model_path = model_dir / "model.onnx"
    model_data_path = model_dir / "model.onnx_data"
    vocab_path = downloads / "vocab.txt"
    model_base = f"https://huggingface.co/{MODEL_ID}/resolve/{MODEL_REVISION}"
    _download(f"{model_base}/onnx/model.onnx", model_path, MODEL_ONNX_SHA256, MODEL_ONNX_SIZE)
    _download(f"{model_base}/onnx/model.onnx_data", model_data_path,
              MODEL_DATA_SHA256, MODEL_DATA_SIZE)
    _download(f"{model_base}/vocab.txt", vocab_path, VOCAB_SHA256, VOCAB_SIZE)

    runtime_root = work / "onnxruntime"
    aar_path = downloads / f"onnxruntime-android-{ORT_VERSION}.aar"
    include_dir, lib_dir = _ensure_ort(aar_path, runtime_root)
    runner_source = Path(__file__).with_name("android_minilm_onnx_runner.cpp")
    runner = work / "android_onnx_embedding_runner"
    runner.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        "clang++", "-std=c++17", "-O2", "-I" + str(include_dir), str(runner_source),
        "-L" + str(lib_dir), "-Wl,-rpath," + str(lib_dir),
        "-lonnxruntime", "-landroid", "-llog", "-o", str(runner),
    ], check=True)

    batches, max_tokens, mean_tokens = _write_token_groups(
        texts, vocab_path, work, "bge_small_agnews", "test",
    )
    vectors = np.empty((len(texts), EXPECTED_DIMENSION), dtype="<f4")
    for batch_number, (tokens_path, indices, padded_length) in enumerate(batches):
        output_path = work / f"bge_small_agnews_embeddings_{padded_length}.bin"
        subprocess.run([str(runner), str(model_path), str(tokens_path),
                        str(output_path), "cls"], check=True)
        batch_vectors = _read_vectors(output_path)
        if len(batch_vectors) != len(indices):
            raise RuntimeError("ONNX runner returned the wrong batch row count")
        vectors[np.asarray(indices, dtype=np.intp)] = batch_vectors
        print(json.dumps({"padding_group": padded_length, "rows_done": len(indices),
                          "groups_done": batch_number + 1, "groups_total": len(batches)}), flush=True)

    norms = np.linalg.norm(vectors, axis=1)
    if not np.isfinite(vectors).all() or not np.allclose(norms, 1.0, atol=2e-5):
        raise RuntimeError("BGE output contains invalid or non-normalized vectors")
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
        "model_external_data_sha256": _sha256(model_data_path),
        "vocab_sha256": _sha256(vocab_path),
        "pooling": "CLS then L2 normalization",
        "query_instruction_applied": False,
        "source_npz_sha256": source_sha,
        "ordered_text_pool_sha256": text_hash,
        "dataset_id": "fancyzhx/ag_news@eb185aade064a813bc0b7f42de02595523103ca4/default/test",
        "pool_rows": len(texts),
        "source_labels_used": False,
        "sequence_length": max_tokens,
        "mean_token_count_including_specials": round(mean_tokens, 3),
        "padding_buckets": [length for _, _, length in batches],
        "runtime": f"onnxruntime-android {ORT_VERSION} C++ API / arm64-v8a",
        "runtime_aar_sha256": _sha256(aar_path),
    }, indent=2))


if __name__ == "__main__":
    main()
