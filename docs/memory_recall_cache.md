# Episodic role recall: target-only ranking and bounded text-feature cache

Date: 2026-12-30. Script: `benchmarks/memory_recall_cache.py`. Raw rows:
`benchmarks/memory_recall_cache_results.jsonl`.

## Question

Role recall in `EpisodicMemoryStore.recall_semantic` decodes all manifest
roles jointly against a union codebook and previously returned the full ranked
list for every role, although callers only rank the requested target role's
candidate pool. It also re-encoded stored concepts and candidate texts on every
recall (only within one call). How much does (a) ranking only the target role
and (b) a bounded per-store text-feature cache reduce repeated-recall cost,
without changing any returned result?

## Changes measured

- `HolographicThoughtCapsule.decode_all_residual_ranked(..., rank_roles=...)`
  and `JointCodebookDecoder.decode_ranked(..., rank_roles=...)` accept an
  optional subset of decoded roles to rank. All roles are still decoded jointly
  for cross-talk cancellation; only the requested roles' candidate lists are
  constructed. Output keeps the subset order; unknown/duplicate subset entries
  raise `ValueError`.
- `EpisodicMemoryStore(..., text_cache_size=1024)` keeps a bounded thread-safe
  LRU cache of Bochner text-feature vectors (read-only arrays), used by
  `commit_episode`, import, query encoding, and role-decoding codebook
  encoding. `text_cache_size=0` disables the persistent cache but keeps the
  local per-call dedup; `clear_text_cache()` empties it, and `close()` clears it
  with the other in-memory caches. Cached vectors cost about `8*dim` bytes
  (roughly 8 KB per entry at `d=1024`), so the default cap is about 8 MB.
- `_rank_role_in_capsule` now requests `rank_roles=[role]`, and recall uses the
  store-level encoder cache when enabled. MCP memory tools already reuse one
  store per DB path, so the warm cache survives across tool calls.

## Protocol

All runs are owner-run synthetic on one Android/Termux VM, fixed seeds, clean
deterministic encoder (`BochnerUnitaryEncoder`, `d=1024`, 160-concept synthetic
text pool), 2 trials/cell.

1. **Decoder microbenchmark** (`rank_roles_subset`): memory-like Bochner
   codebook (`K` stored concepts + 10 candidates), K in {32, 96}, full vs
   target-only ranking at `refine_passes` {0, 8}; 3 timed calls per trial
   (median). Verifies the target ranking is identical.
2. **End-to-end repeated recall** (`memory_text_cache_recall`): K in {32, 96},
   10 candidate concepts, `top_k` in {1, 3}; 2 episodes/cell for `top_k=1` and
   3 for `top_k=3`. Each variant opens a fresh store, warms only the SQLite
   vector index with a plain recall, then times the first role recall
   (`first_ms`) and the median of 3 subsequent identical role recalls
   (`warm_ms`, `top_k`, `role_to_unbind`, same candidate pool). Variants:
   - `legacy_full_no_cache`: benchmark-local subclass restoring the old
     full-ranked `_rank_role_in_capsule` path, `text_cache_size=0`.
   - `subset_no_cache`: new target-only ranking, `text_cache_size=0`.
   - `subset_text_cache`: new target-only ranking, `text_cache_size=1024`.
   The decoded results, scores, and episode ordering are compared across all
   three variants for equality.

## Results

### Target-only ranking microbenchmark

| K | codebook | refine | full ranked ms | target-only ms | speedup | same target ranking | target Top-1 |
|---:|---:|---:|---:|---:|---:|---|---:|
| 32 | 42 | 0 | 8.47 | 6.82 | 1.24x | yes | 2/2 |
| 96 | 106 | 8 | 57.98 | 51.80 | 1.12x | yes | 2/2 |

### Repeated `recall_semantic(..., role_to_unbind=...)`

`first_ms` is the first role recall after index warmup (text cache cold);
`warm_ms` is median of 3 identical subsequent recalls. Format:
legacy / subset-no-cache / subset-text-cache.

| K | candidates | top_k | first_ms (legacy / subset / cache) | warm_ms (legacy / subset / cache) | warm speedup vs legacy | vs subset no-cache | same results |
|---:|---:|---:|---|---|---:|---:|---|
| 32 | 10 | 1 | 18.91 / 17.47 / 17.15 | 18.26 / 16.92 / 4.42 | **4.13x** | **3.83x** | yes |
| 96 | 10 | 1 | 82.05 / 76.61 / 75.88 | 82.21 / 75.88 / 44.38 | **1.85x** | **1.71x** | yes |
| 96 | 10 | 3 | 213.21 / 213.34 / 208.35 | 207.39 / 190.66 / 143.98 | **1.44x** | **1.32x** | yes |

All returned results were exactly equal across variants in every measured
cell (`same_results_across_variants=True`), and target rankings matched in the
microbenchmark. The first recall gains little from the persistent text cache
because it fills the cache on that call; the benefit appears on repeated or
overlapping queries (and across MCP tool calls reusing a store). At high load
`refine_passes=8` dominates decode time, so the text-cache gain is smaller than
in the low-load K=32 cell.

## Caveats

Owner-run synthetic timings on a shared Android/Termux VM, 2 trials/cell and 3
median warm calls; absolute milliseconds and speedups depend on CPU load and
not independently replicated. The synthetic pool has substantial text overlap
between episodes (which favors the cache); unrelated random texts or unique
concepts would show different hit rates. The cache is per store instance and
keyed by text only within that store's fixed `BochnerUnitaryEncoder`
configuration; mutating encoder configuration after caching is unsupported. It
is a speed/memory optimization only: recall semantics, heuristic joint
decoding, and the `min_cosine` caveat are unchanged. Results were checked for
equality only on these fixed synthetic cases, not as a general proof for
arbitrary concurrent mutation of encoder state.

## Reproduction

```sh
PYTHONPATH=src python benchmarks/memory_recall_cache.py
```
