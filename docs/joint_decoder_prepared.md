# Shared-codebook spectral decoder and vectorized joint scoring

Date: 2026-12-30. Script: `benchmarks/joint_decoder_prepared.py`. Raw rows:
`benchmarks/joint_decoder_prepared_results.jsonl`.

## Question

Joint residual decoding recomputes the codebook RFFT, candidate norms, and
role RFFTs on every call, and the old top-1/checked code paths built the full
per-role ranked list (all `M` tuples) before discarding it. How much runtime
can be removed without changing any decoded concept or cosine, both for
single-capsule calls and for repeated calls over a shared codebook?

## Protocol

- Synthetic clean float64 capsules: unitary codebook (`namespace_seed=20261230`,
  `sample_unitary_codebook`), `K` distinct roles with weights `U(0.5, 1.0)`.
- Cells `(d, M, K)`: `(1024, 256, 16)`, `(1024, 256, 48)`,
  `(1024, 256, 128)`, `(2048, 512, 96)`.
- `refine_passes` in `{0, 8}`; 2 fixed-seed trials/cell; 2 timed calls per
  variant/trial (median reported); variant execution order rotates between
  repeats. The legacy implementation is copied verbatim into the benchmark
  script as `legacy_decode_ranked`.
- Variants:
  - `legacy_top1`: old `decode_all_residual` behavior (full ranked list, then
    take top-1).
  - `legacy_ranked`: old `decode_all_residual_ranked`.
  - `capsule_top1` / `capsule_checked` / `capsule_ranked`: new capsule methods
    (same signatures; no prepared object).
  - `prepared_top1` / `prepared_checked` / `prepared_ranked`: a single
    `JointCodebookDecoder` constructed once per trial, warmed by one call, then
    reused (its bounded role-spectrum cache stays warm).
- The preparation cost (`JointCodebookDecoder(...)` construction) and the
  first ("cold") prepared decode call are timed separately and excluded from
  the warm prepared timings.
- Core changes measured:
  1. Batched time-domain start-order scoring replaces a complex GEMM for the
     initial role ordering.
  2. Final other-branches-cancelled scoring is batched (`irfft` all roles +
     one real BLAS matmul) instead of a per-role loop.
  3. `decode_all_residual` and `decode_all_residual_checked` no longer build
     full ranked tuple lists; `decode_all_residual_ranked` still returns the
     same complete ranking.
  4. `JointCodebookDecoder` copies/protects the codebook, precomputes its
     spectral plan, and keeps a bounded role-spectrum cache (default max 1024
     roles; each cached spectrum uses roughly `8*dim` bytes, e.g. ~8 MB at
     `d=1024` per 1024 roles).
- Correctness check: every trial compares old vs new capsule and prepared
  rankings (all `M` candidates, order and cosine); disagreement count and
  maximum absolute cosine difference are recorded.

## Results

Warm prepared times exclude the construction and cold-call costs shown in the
rightmost column. `x` is speedup vs the matching legacy baseline.

| d / M / K | refine | legacy top1 ms | capsule top1 ms (x) | prepared top1 ms (x) | prepare + cold ms |
|---|---:|---:|---:|---:|---:|
| 1024 / 256 / 16 | 0 | 21.68 | 14.54 (1.49x) | 8.52 (2.54x) | 7.48 + 9.23 |
| 1024 / 256 / 16 | 8 | 24.02 | 17.18 (1.40x) | 10.44 (2.30x) | 7.47 + 10.77 |
| 1024 / 256 / 48 | 0 | 53.50 | 29.70 (1.80x) | 22.09 (2.42x) | 8.06 + 24.11 |
| 1024 / 256 / 48 | 8 | 64.78 | 39.31 (1.65x) | 35.40 (1.83x) | 8.12 + 32.27 |
| 1024 / 256 / 128 | 0 | 126.90 | 63.29 (2.01x) | 51.37 (2.47x) | 7.72 + 55.36 |
| 1024 / 256 / 128 | 8 | 205.02 | 150.89 (1.36x) | 144.56 (1.42x) | 7.90 + 110.68 |
| 2048 / 512 / 96 | 0 | 302.16 | 155.40 (1.94x) | 126.55 (2.39x) | 36.03 + 169.92 |
| 2048 / 512 / 96 | 8 | 334.95 | 199.63 (1.68x) | 164.99 (2.03x) | 36.95 + 191.44 |

Full ranking output (`decode_all_residual_ranked`) still builds `K*M` Python
tuples, so its gain is smaller but positive:

| d / M / K | refine | legacy ranked ms | capsule ranked ms (x) | prepared ranked ms (x) |
|---|---:|---:|---:|---:|
| 1024 / 256 / 16 | 0 | 21.51 | 18.41 (1.17x) | 12.85 (1.67x) |
| 1024 / 256 / 16 | 8 | 23.93 | 21.19 (1.13x) | 14.00 (1.71x) |
| 1024 / 256 / 48 | 0 | 52.53 | 42.90 (1.22x) | 34.02 (1.54x) |
| 1024 / 256 / 48 | 8 | 62.49 | 50.66 (1.23x) | 45.97 (1.36x) |
| 1024 / 256 / 128 | 0 | 122.90 | 90.97 (1.35x) | 81.93 (1.50x) |
| 1024 / 256 / 128 | 8 | 218.57 | 187.85 (1.16x) | 176.62 (1.24x) |
| 2048 / 512 / 96 | 0 | 278.76 | 195.18 (1.43x) | 174.82 (1.59x) |
| 2048 / 512 / 96 | 8 | 332.55 | 252.77 (1.32x) | 202.66 (1.64x) |

Checked-path speedups are similar to top-1 (`capsule_checked` 1.31-2.05x,
`prepared_checked` 1.43-2.67x; all values in the JSONL). Across all cells and
candidates there were **0 top-1/order mismatches** and the maximum absolute
cosine difference was **1.33e-15**. The legacy mean Top-1 was unchanged (1.0
in every cell except the K=128 greedy cell at 0.6719, where refinement raised
it to 1.0); this benchmark changes runtime, not decoding accuracy.

## Interpretation and payback

- The new capsule methods alone speed up every top-1/checked call (1.36-2.05x
  versus the old implementation) without any API change or prepared object.
- A reused `JointCodebookDecoder` adds the codebook/role-spectrum cache benefit
  (up to 2.54x vs legacy top-1 in these cells). The construction + cold-call
  cost is shown separately: for `d=1024` it is roughly 16-63 ms, so in most
  cells the prepared decoder pays back after about 2 calls; at `d=2048/K=96`
  it paid back by the 3rd call in this measurement. For a single capsule, use
  the capsule method (or `decode_many` only when decoding multiple capsules
  with a shared codebook); warm timings are not a single-call speed claim.
- `JointCodebookDecoder` accepts arbitrary roles beyond the constructor-time
  set and caches their spectra lazily, so `decode_many` works when capsules
  have different manifest roles too.

## Caveats

Owner-run synthetic timings on one Android/Termux VM, 2 trials/cell and 2
repeats/variant; the host is shared and runtime varies with CPU load, so
absolute milliseconds and speedup ratios are device-dependent and not
independent replication. Capsules are clean float64 with unit-unitary codebook
rows, fixed seed, and `K` up to 128 / `d` up to 2048; noisy channels,
fp16-wire capsules, learned embeddings, other codebooks, and extreme sizes were
not tested. Equivalence was checked against the legacy code on these fixed
seeds (0 order mismatches, max cosine difference 1.33e-15), not as a general
floating-point identity proof: batching changes operation order at ~1e-15
levels, and exact ties could in principle order differently. The role cache is
local to a decoder instance and uses about `8*dim` bytes per cached role; with
the default cap of 1024 roles that is roughly 8 MB at `d=1024` and 16 MB at
`d=2048`.

## Reproduction

```sh
PYTHONPATH=src python benchmarks/joint_decoder_prepared.py
```
