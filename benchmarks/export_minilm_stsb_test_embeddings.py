"""Export a pinned MiniLM embedding pool from pinned text columns.

No Python ML packages are required. This downloads the public ONNX model,
vocabulary and Android ONNX Runtime AAR, uses the included C++ runner, and
writes a local NPZ accepted by learned_embedding_precision_frontier.py.
Texts/embeddings stay at the requested local output path; they are not added
to the repository by this script.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
import unicodedata
import urllib.parse
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np


MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
DATASET_ID = "sentence-transformers/stsb"
DATASET_REVISION = "ab7a5ac0e35aa22088bdcf23e7fd99b220e53308"
ORT_VERSION = "1.32.0"
ORT_AAR_SHA256 = "8e8dbb412ed4939675a157702f0c1e3621b436a645af7f7244536ac20bfad628"
MODEL_ONNX_SHA256 = "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452"
VOCAB_SHA256 = "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3"
MODEL_ONNX_SIZE = 90_405_214
MAX_SEQUENCE_LENGTH = 256
PAGE_SIZE = 100


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _download(url: str, path: Path, expected_sha: str, expected_size: int | None = None) -> None:
    if path.exists() and _sha256(path) == expected_sha:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    request = urllib.request.Request(url, headers={"User-Agent": "HoloNeuralese-embedding-study/1"})
    digest = hashlib.sha256()
    size = 0
    with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as target:
        while True:
            block = response.read(1024 * 1024)
            if not block:
                break
            target.write(block)
            digest.update(block)
            size += len(block)
    if digest.hexdigest() != expected_sha:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"SHA-256 mismatch for {url}: {digest.hexdigest()}")
    if expected_size is not None and size != expected_size:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"size mismatch for {url}: {size} != {expected_size}")
    os.replace(partial, path)


def _fetch_text_pool(dataset_id: str, revision: str, config: str, split: str,
                     text_columns: list[str]) -> tuple[list[str], int, str]:
    texts = []
    seen = set()
    offset = 0
    total = None
    response_hash = hashlib.sha256()
    while total is None or offset < total:
        query = urllib.parse.urlencode({
            "dataset": dataset_id,
            "config": config,
            "split": split,
            "revision": revision,
            "offset": offset,
            "length": PAGE_SIZE,
        })
        url = "https://datasets-server.huggingface.co/rows?" + query
        request = urllib.request.Request(url, headers={"User-Agent": "HoloNeuralese-embedding-study/1"})
        for attempt in range(7):
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    payload = response.read()
                break
            except urllib.error.HTTPError as error:
                if error.code not in {429, 503} or attempt == 6:
                    raise
                retry_after = error.headers.get("Retry-After")
                try:
                    delay = float(retry_after) if retry_after else min(60.0, 2.0 ** attempt)
                except ValueError:
                    delay = min(60.0, 2.0 ** attempt)
                time.sleep(max(1.0, min(delay, 60.0)))
        response_hash.update(payload)
        page = json.loads(payload)
        if total is None:
            total = int(page["num_rows_total"])
        for item in page["rows"]:
            row = item["row"]
            # Only the explicitly selected text columns enter the embedding
            # pool. Any labels or scores in the source row are ignored.
            for field in text_columns:
                if field not in row or not isinstance(row[field], str):
                    raise RuntimeError(f"requested text column {field!r} is missing or not a string")
                text = row[field]
                if text not in seen:
                    seen.add(text)
                    texts.append(text)
        offset += len(page["rows"])
        if not page["rows"]:
            break
        if offset % 1000 < PAGE_SIZE or offset >= total:
            print(json.dumps({"dataset_rows_fetched": min(offset, total),
                              "dataset_rows_total": total}), flush=True)
        time.sleep(3.0)
    if total is None or not texts:
        raise RuntimeError("pinned dataset split returned no text rows")
    return texts, total, response_hash.hexdigest()


def _is_whitespace(char: str) -> bool:
    return char in " \t\n\r" or unicodedata.category(char) == "Zs"


def _is_control(char: str) -> bool:
    return unicodedata.category(char) in {"Cc", "Cf"} and char not in "\t\n\r"


def _is_punctuation(char: str) -> bool:
    code = ord(char)
    if (33 <= code <= 47) or (58 <= code <= 64) or (91 <= code <= 96) or (123 <= code <= 126):
        return True
    return unicodedata.category(char).startswith("P")


def _is_chinese_char(code: int) -> bool:
    return (
        0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF or
        0x20000 <= code <= 0x2A6DF or 0x2A700 <= code <= 0x2B73F or
        0x2B740 <= code <= 0x2B81F or 0x2B820 <= code <= 0x2CEAF or
        0xF900 <= code <= 0xFAFF or 0x2F800 <= code <= 0x2FA1F
    )


def _wordpiece(token: str, vocab: dict[str, int]) -> list[int]:
    if len(token) > 100:
        return [vocab["[UNK]"]]
    pieces = []
    start = 0
    while start < len(token):
        end = len(token)
        piece_id = None
        while start < end:
            piece = token[start:end] if start == 0 else "##" + token[start:end]
            if piece in vocab:
                piece_id = vocab[piece]
                break
            end -= 1
        if piece_id is None:
            return [vocab["[UNK]"]]
        pieces.append(piece_id)
        start = end
    return pieces


def _tokenize(text: str, vocab: dict[str, int]) -> list[int]:
    cleaned = []
    for char in text:
        if char in "\x00\ufffd" or _is_control(char):
            continue
        if _is_whitespace(char):
            cleaned.append(" ")
            continue
        if _is_chinese_char(ord(char)):
            cleaned.extend((" ", char, " "))
        else:
            cleaned.append(char)
    normalized = "".join(cleaned).lower()
    normalized = "".join(
        char for char in unicodedata.normalize("NFD", normalized)
        if unicodedata.category(char) != "Mn"
    )
    basic = []
    for whitespace_token in normalized.strip().split():
        current = []
        for char in whitespace_token:
            if _is_punctuation(char):
                if current:
                    basic.append("".join(current))
                    current = []
                basic.append(char)
            else:
                current.append(char)
        if current:
            basic.append("".join(current))

    pieces = [vocab["[CLS]"]]
    for token in basic:
        pieces.extend(_wordpiece(token, vocab))
    pieces = pieces[:MAX_SEQUENCE_LENGTH - 1]
    pieces.append(vocab["[SEP]"])
    return pieces


def _tokenize_texts(texts: list[str], vocab_path: Path) -> list[list[int]]:
    with vocab_path.open("r", encoding="utf-8") as source:
        vocab = {line.rstrip("\n\r"): index for index, line in enumerate(source)}
    required = {"[PAD]", "[UNK]", "[CLS]", "[SEP]"}
    if not required.issubset(vocab):
        raise RuntimeError("vocabulary is missing required BERT special tokens")
    return [_tokenize(text, vocab) for text in texts]


def _write_global_token_file(tokenized: list[list[int]], path: Path) -> tuple[int, float]:
    # Preserve the original STS-B path: one dynamically padded matrix.
    length = max(len(sequence) for sequence in tokenized)
    ids = np.zeros((len(tokenized), length), dtype="<i8")
    mask = np.zeros_like(ids)
    for index, sequence in enumerate(tokenized):
        ids[index, :len(sequence)] = sequence
        mask[index, :len(sequence)] = 1
    types = np.zeros_like(ids)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as target:
        target.write(struct.pack("<II", len(tokenized), length))
        target.write(ids.tobytes(order="C"))
        target.write(mask.tobytes(order="C"))
        target.write(types.tobytes(order="C"))
    return length, float(np.mean([len(sequence) for sequence in tokenized]))


def _write_token_groups(texts: list[str], vocab_path: Path, work: Path,
                       safe_dataset: str, safe_split: str):
    tokenized = _tokenize_texts(texts, vocab_path)
    # Bucket by right-padding length. Attention-mask mean pooling is invariant
    # to extra right pads; this avoids running every short row at the longest
    # sequence length in the full dataset.
    buckets = {length: [] for length in (32, 64, 128, 256)}
    for index, sequence in enumerate(tokenized):
        bucket = next((length for length in buckets if len(sequence) <= length), None)
        if bucket is None:
            raise RuntimeError("token sequence exceeded the pinned 256-token limit")
        buckets[bucket].append(index)

    batches = []
    work.mkdir(parents=True, exist_ok=True)
    for length, indices in buckets.items():
        if not indices:
            continue
        ids = np.zeros((len(indices), length), dtype="<i8")
        mask = np.zeros_like(ids)
        for row, index in enumerate(indices):
            sequence = tokenized[index]
            ids[row, :len(sequence)] = sequence
            mask[row, :len(sequence)] = 1
        types = np.zeros_like(ids)
        path = work / f"{safe_dataset}_{safe_split}_tokens_{length}.bin"
        with path.open("wb") as target:
            target.write(struct.pack("<II", len(indices), length))
            target.write(ids.tobytes(order="C"))
            target.write(mask.tobytes(order="C"))
            target.write(types.tobytes(order="C"))
        batches.append((path, indices, length))
    maximum_length = max(len(sequence) for sequence in tokenized)
    mean_tokens = float(np.mean([len(sequence) for sequence in tokenized]))
    return batches, maximum_length, mean_tokens


def _ensure_ort(aar_path: Path, runtime_root: Path) -> tuple[Path, Path]:
    if not aar_path.exists() or _sha256(aar_path) != ORT_AAR_SHA256:
        url = f"https://repo1.maven.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/{ORT_VERSION}/onnxruntime-android-{ORT_VERSION}.aar"
        _download(url, aar_path, ORT_AAR_SHA256)
    header = runtime_root / "headers"
    library = runtime_root / "jni" / "arm64-v8a" / "libonnxruntime.so"
    if not header.exists() or not library.exists():
        runtime_root.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(aar_path) as archive:
            for member in archive.infolist():
                if member.filename.startswith("headers/") or member.filename == "jni/arm64-v8a/libonnxruntime.so":
                    archive.extract(member, runtime_root)
    if not (header / "onnxruntime_cxx_api.h").exists() or not library.exists():
        raise RuntimeError("Android ONNX Runtime AAR is missing C++ headers or arm64 library")
    return header, library.parent


def _run() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=os.path.join(tempfile.gettempdir(), "minilm_stsb_test_embeddings.npz"))
    parser.add_argument("--work-dir", default=os.path.join(tempfile.gettempdir(), "holoneuralese-minilm-stsb"))
    parser.add_argument("--dataset-id", default=DATASET_ID)
    parser.add_argument("--dataset-revision", default=DATASET_REVISION)
    parser.add_argument("--dataset-config", default="default")
    parser.add_argument("--split", default="test")
    parser.add_argument("--text-columns", nargs="+", default=["sentence1", "sentence2"])
    parser.add_argument("--padding-mode", choices=("global", "buckets"), default="global")
    args = parser.parse_args()
    if os.uname().machine not in {"aarch64", "arm64"}:
        raise RuntimeError("this pinned ONNX Runtime AAR runner is for Android ARM64")
    compiler = "clang++"
    if not shutil_which(compiler):
        raise RuntimeError("clang++ is required; install it with pkg install clang")

    work = Path(args.work_dir)
    downloads = work / "downloads"
    model_path = downloads / "model.onnx"
    vocab_path = downloads / "vocab.txt"
    aar_path = downloads / f"onnxruntime-android-{ORT_VERSION}.aar"
    model_url = f"https://huggingface.co/{MODEL_ID}/resolve/{MODEL_REVISION}/onnx/model.onnx"
    vocab_url = f"https://huggingface.co/{MODEL_ID}/resolve/{MODEL_REVISION}/vocab.txt"
    _download(model_url, model_path, MODEL_ONNX_SHA256, MODEL_ONNX_SIZE)
    _download(vocab_url, vocab_path, VOCAB_SHA256)

    ort_root = work / "onnxruntime"
    include_dir, lib_dir = _ensure_ort(aar_path, ort_root)
    source = Path(__file__).with_name("android_minilm_onnx_runner.cpp")
    runner = work / "android_minilm_onnx_runner"
    command = [
        compiler, "-std=c++17", "-O2", "-I" + str(include_dir), str(source),
        "-L" + str(lib_dir), "-Wl,-rpath," + str(lib_dir),
        "-lonnxruntime", "-landroid", "-llog", "-o", str(runner),
    ]
    subprocess.run(command, check=True)

    texts, row_count, dataset_response_hash = _fetch_text_pool(
        args.dataset_id, args.dataset_revision, args.dataset_config,
        args.split, args.text_columns,
    )
    safe_dataset = re.sub(r"[^a-zA-Z0-9_-]+", "_", args.dataset_id.rsplit("/", 1)[-1])
    safe_split = re.sub(r"[^a-zA-Z0-9_-]+", "_", args.split)
    if args.padding_mode == "global":
        tokenized = _tokenize_texts(texts, vocab_path)
        token_path = work / f"{safe_dataset}_{safe_split}_tokens_global.bin"
        seq_len, mean_tokens = _write_global_token_file(tokenized, token_path)
        batches = [(token_path, list(range(len(texts))), seq_len)]
    else:
        batches, seq_len, mean_tokens = _write_token_groups(
            texts, vocab_path, work, safe_dataset, safe_split,
        )
    vectors = np.empty((len(texts), 384), dtype="<f4")
    for batch_number, (token_path, indices, padded_length) in enumerate(batches):
        embedding_path = work / f"{safe_dataset}_{safe_split}_embeddings_{padded_length}.bin"
        subprocess.run([str(runner), str(model_path), str(token_path), str(embedding_path)], check=True)
        with embedding_path.open("rb") as source_file:
            count, dimension = struct.unpack("<II", source_file.read(8))
            batch_vectors = np.frombuffer(source_file.read(), dtype="<f4").reshape(count, dimension)
        if count != len(indices) or dimension != 384:
            raise RuntimeError(f"unexpected output in padding group {padded_length}: {batch_vectors.shape}")
        vectors[np.asarray(indices, dtype=np.intp)] = batch_vectors
        print(json.dumps({"padding_group": padded_length, "rows_done": count,
                          "groups_done": batch_number + 1, "groups_total": len(batches)}), flush=True)
    count, dimension = vectors.shape
    if count != len(texts) or dimension != 384 or not np.isfinite(vectors).all():
        raise RuntimeError(f"unexpected embedding output shape or values: {vectors.shape}")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=2e-5):
        raise RuntimeError("ONNX runner output is not unit-normalized")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, embeddings=vectors, texts=np.asarray(texts, dtype=np.str_))
    print(json.dumps({
        "complete": True,
        "output": str(output),
        "embedding_shape": list(vectors.shape),
        "unique_texts": len(texts),
        "source_rows": row_count,
        "sequence_length": seq_len,
        "padding_buckets": [length for _, _, length in batches],
        "padding_mode": args.padding_mode,
        "mean_token_count_including_specials": round(mean_tokens, 3),
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "model_sha256": _sha256(model_path),
        "runtime": f"onnxruntime-android {ORT_VERSION} C++ API / arm64-v8a",
        "runtime_aar_sha256": _sha256(aar_path),
        "dataset_id": args.dataset_id,
        "dataset_revision": args.dataset_revision,
        "dataset_config": args.dataset_config,
        "dataset_split": args.split,
        "text_columns": args.text_columns,
        "dataset_response_sha256": dataset_response_hash,
        "scores_used": False,
    }, indent=2))


def shutil_which(command: str) -> str | None:
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        candidate = Path(entry) / command
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


if __name__ == "__main__":
    _run()
