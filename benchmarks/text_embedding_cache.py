"""Text feature embedding cache benchmark: cold vs warm calls.

Measures ``lightweight_text_embedding`` and ``BochnerUnitaryEncoder.encode_text``
on 64 fixed synthetic texts, cold (cache cleared, first call per text) versus
warm LRU-cached repeats (20 passes). Cache is bounded to 1,024 entries and
returns writable copies; inputs longer than 16,384 characters are not cached.

Owner-run synthetic microbenchmark on one host; not independent replication.

Output: benchmarks/text_embedding_cache_results.jsonl
Run:    PYTHONPATH=src python benchmarks/text_embedding_cache.py
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import BochnerUnitaryEncoder, lightweight_text_embedding
from holoneuralese.semantic_rff import _lightweight_text_embedding_cached

OUT = os.path.join(
    os.path.dirname(__file__), "text_embedding_cache_results.jsonl"
)
TEXTS = [
    f"space concept {i} telemetry data server network key {i % 7}"
    for i in range(64)
]
REPEATS = 20


def timed_loop(fn):
    t0 = time.perf_counter()
    for _ in range(REPEATS):
        for text in TEXTS:
            fn(text)
    return time.perf_counter() - t0


def main():
    rows = []
    for name, encoder in (
        ("lightweight_text_embedding", None),
        (
            "encode_text",
            BochnerUnitaryEncoder(dim=1024, d_emb=64),
        ),
    ):
        if encoder is None:
            fn = lambda text: lightweight_text_embedding(text, d_emb=128)
        else:
            fn = lambda text: encoder.encode_text(text)

        _lightweight_text_embedding_cached.cache_clear()
        t0 = time.perf_counter()
        for text in TEXTS:
            fn(text)
        cold_total = time.perf_counter() - t0
        cold_ms = 1000.0 * cold_total / len(TEXTS)

        t0 = time.perf_counter()
        for _ in range(REPEATS):
            for text in TEXTS:
                fn(text)
        warm_total = time.perf_counter() - t0
        warm_ms = 1000.0 * warm_total / (REPEATS * len(TEXTS))

        info = _lightweight_text_embedding_cached.cache_info()
        expected_hits = REPEATS * len(TEXTS)
        expected_misses = len(TEXTS)
        assert info.maxsize == 1024
        assert info.hits == expected_hits, (info.hits, expected_hits)
        assert info.misses == expected_misses, (info.misses, expected_misses)
        assert info.currsize == len(TEXTS), (info.currsize, len(TEXTS))
        row = {
            "experiment": "text_embedding_cache",
            "function": name,
            "texts": len(TEXTS),
            "warm_repeats": REPEATS,
            "cache_maxsize": info.maxsize,
            "cold_mean_ms": round(cold_ms, 6),
            "warm_mean_ms": round(warm_ms, 6),
            "speedup": round(cold_ms / warm_ms, 2) if warm_ms > 0 else None,
            "warm_ops_per_sec": round(1000.0 / warm_ms, 1) if warm_ms > 0 else None,
            "cache_hits": info.hits,
            "cache_misses": info.misses,
            "cache_currsize": info.currsize,
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
