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

`BochnerUnitaryEncoder.encode_text` now also memoises the complete default
unitary phase vector in a bounded LRU (512 entries) keyed by
`(dim, d_emb, gamma, seed, text)` for texts up to 16,384 characters; cached
arrays are read-only and callers receive writable copies, and custom
embeddings bypass the cache. `clear_text_embedding_caches()` clears both
caches and resets encoded-text hit/miss counters; `text_encoding_cache_stats()`
reports maxsize/currsize/hits/misses.

## Benchmark

64 fixed synthetic texts, caches cleared before the cold pass (one call per
text), then 20 warm repeats over the same texts (1,280 calls; cache hits
1,280, misses 64, currsize 64), on one host:

| function | cache maxsize | cold ms/call | warm ms/call | speedup | warm ops/s |
|---|---:|---:|---:|---:|---:|
| `lightweight_text_embedding(d_emb=128)` | 1024 | 0.258165 | **0.001051** | **245×** | ~951,074 |
| `BochnerUnitaryEncoder(dim=1024, d_emb=64).encode_text` | 512 | 0.401803 | **0.002209** | **181.9×** | ~452,678 |

The embedding cache removes repeated hashing/Unicode-feature work; the encoded
text cache also skips the matrix multiply and inverse FFT for repeated default
texts. A cold `encode_text` call includes constructing the phase projection and
hashing, so its cold time is slightly higher than embedding-only.

## Caveats

Owner-run synthetic microbenchmark on one host; timings vary with host load,
text length, and number of unique strings. The lightweight embedding cache
holds up to 1,024 entries (roughly 1 MB at d_emb=128), while the encoded-text
cache holds up to 512 unitary vectors (roughly 4 MB at dim=1024); both are
thread-safe and retain recent strings, so high-cardinality unique-text
workloads see little benefit. Texts over 16,384 characters are not cached.
This changes no semantic or cryptographic claims; the small synonym table is
still not a learned semantic model.

## Reproduction

```sh
PYTHONPATH=src python benchmarks/text_embedding_cache.py
```
