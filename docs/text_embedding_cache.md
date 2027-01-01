# Text-feature embedding cache

Date: 2027-01-01. Script: `benchmarks/text_embedding_cache.py`. Raw rows:
`benchmarks/text_embedding_cache_results.jsonl`.

## Change

`lightweight_text_embedding(text, d_emb=128)` (`semantic_rff.py`) now memoises
its deterministic hashed word/character vector in a bounded thread-safe
`lru_cache(maxsize=1024)` keyed by `(text, d_emb)` for inputs up to 16,384
characters. Cached arrays are stored read-only and each caller receives a
writable copy, so mutating a returned vector cannot corrupt the cache. Longer
inputs bypass the cache and are computed directly. The feature values,
NFKC/case/Unicode behavior, synonym table, and returned vectors are unchanged.

`BochnerUnitaryEncoder.encode_text` benefits indirectly because it calls
`lightweight_text_embedding` for default text inputs; the FFT phase projection
still runs per call. Callers with external custom embeddings are unaffected.

## Benchmark

64 fixed synthetic texts, cache cleared before the cold pass (one call per
text), then 20 warm repeats over the same texts (1,280 calls; cache hits
1,280, misses 64, currsize 64), on one host:

| function | cold ms/call | warm ms/call | speedup | warm ops/s |
|---|---:|---:|---:|---:|
| `lightweight_text_embedding(d_emb=128)` | 0.372102 | **0.001489** | **250×** | ~671,753 |
| `BochnerUnitaryEncoder(dim=1024, d_emb=64).encode_text` | 0.663782 | **0.115515** | **5.75×** | ~8,657 |

The embedding cache removes repeated hashing/Unicode-feature work; the
remaining `encode_text` time is the matrix multiply and inverse FFT for the
unitary phase vector.

## Caveats

Owner-run synthetic microbenchmark on one host; timings vary with host load,
text length, and number of unique strings. The cache holds up to 1,024 entries
(roughly 1 MB at d_emb=128), so high-cardinality unique-text workloads see
little benefit and bounded memory still retains recent strings; texts over
16,384 characters are not cached. This changes no semantic or cryptographic
claims; the small synonym table is still not a learned semantic model.

## Reproduction

```sh
PYTHONPATH=src python benchmarks/text_embedding_cache.py
```
