# Decoder counting-bound study (2026-12-31)

**Question.** How far can the joint residual decoder (greedy → block-coordinate
refinement → multi-start) push the load `K` of a single capsule at fixed
dimension `d` and codebook size `M`, and does the empirical frontier track the
counting bound `K · log2(M) ≤ d`?

**Counting argument (heuristic).** A capsule encodes `K` role-value pairs from
an `M`-item codebook, so `M^K` distinct assignments exist while `psi ∈ R^d`.
Distinguishing `M^K` states from `d` real numbers needs roughly
`K log2(M) ≤ d`; beyond that recovery is not identifiable from the discrete
choice alone. This is not a theorem for this model: weights are continuous
positive amplitudes (extra side information), vectors are structured unitary
codebooks, and near the bound the geometry matters. We therefore measure the
frontier rather than claim the bound as a guarantee.
`counting_capacity_bound(dim, codebook_size)` returns `floor(dim / log2(M))`
as an explicitly heuristic guide.

## Protocol

- Synthetic unit-unitary codebooks (`sample_unitary_codebook`, default seed),
  `M ∈ {256, 512}`, roles `r0..r(K-1)`, weights ~ U(0.5, 1), branch values
  drawn without replacement.
- Capsule round-trips through the fp16 `ntp1://` URI (or binary `i4`/`i8`
  frames for the precision cell).
- Decoders:
  - `single`: `decode_against_codebook` per role (legacy reference)
  - `greedy`: `decode_all_residual(..., refine_passes=0)`
  - `refine8`: `decode_all_residual(..., refine_passes=8)`
  - `refine8_r4`: `refine_passes=8, restarts=4`
- Metric: per-capsule branch Top-1 (fraction of K roles correct), mean over
  trials; 95% CI is a bootstrap percentile interval over those trial values
  (coarse with 2–5 trials).
- Seeds/cells are in `benchmarks/decoder_counting_bound.py`; raw rows in
  `benchmarks/decoder_counting_bound_results.jsonl`.
- Machine: Android/Termux ARM64 VM (timings vary).

## Cell A — ratio sweep at d=1024

`ratio = K · log2(M) / d`.

| M | K | ratio | single | greedy | refine8 | refine8 + 4 restarts |
|---|---|---|---|---|---|---|
| 256 | 64 | 0.500 | 0.785 | 1.000 | 1.000 | — |
| 256 | 96 | 0.750 | 0.617 | 0.995 | 1.000 | — |
| 256 | 112 | 0.875 | 0.598 | 0.857 [0.790, 0.935] | **1.000** | — |
| 256 | 128 | 1.000 | 0.510 | 0.611 [0.500, 0.725] | 0.883 [0.648, 1.000] | — |
| 256 | 144 | 1.125 | — | 0.330 | 0.359 | — |
| 512 | 57 | 0.501 | 0.813 | 1.000 | 1.000 | — |
| 512 | 85 | 0.747 | 0.631 | 1.000 | 1.000 | — |
| 512 | 99 | 0.870 | — | 0.926 | 1.000 | — |
| 512 | 113 | 0.993 | 0.454 | 0.546 | **1.000** | — |
| 512 | 128 | 1.125 | — | 0.422 | 0.591 | — |

(4 trials per cell for M=256, 3 for M=512.)

## Cell B — boundary confirmations (ratio ≈ 1.0)

| d | M | K | ratio | single | greedy | refine8 | refine8 + 4 restarts |
|---|---|---|---|---|---|---|---|
| 512 | 256 | 64 | 1.000 | 0.509 | 0.466 | 0.697 [0.488, 0.906] | **0.888 [0.663, 1.000]** |
| 2048 | 256 | 256 | 1.000 | 0.479 | 0.523 | 0.875 [0.625, 1.000] | 0.893 [0.679, 1.000] |
| 4096 | 512 | 448 | 0.984 | 0.480 | 0.599 | **1.000** | — |

(5 trials for d=512/2048, 2 trials for d=4096. An earlier 3-trial d=4096
run at seed 5 also gave refine8 1.000; per-trial variance near the boundary
is large and is visible in the JSONL `per_trial_top1` values.)

## Cell C — compact capsule precision at d=1024, M=256, K=112 (ratio 0.875)

Capsules encoded as fp16 URI vs raw binary i8/i4 frames
(3 trials, 3 shared seeds for a cell):

| precision | greedy | refine8 |
|---|---|---|
| f16 | 0.854 | **1.000** |
| i8 | 0.771 | **1.000** |
| i4 | 0.765 | **1.000** |

## Codebook-size scaling (M=1024 / 4096, 2027-02-04)

`benchmarks/counting_bound_codebook_scaling.py` repeats the ratio ~0.875 and
~1.0 cells with larger codebooks (4 trials/cell, d=1024 or 2048, weights
U(0.5,1), fp16 round-trip; results in
`benchmarks/counting_bound_codebook_scaling_results.jsonl`):

| d | M | K | ratio | single | greedy | refine8 |
|---|---|---|---|---|---|---|
| 1024 | 1024 | 89 | 0.869 | 0.525 | 0.893 | **1.000** |
| 1024 | 1024 | 102 | 0.996 | 0.476 | 0.723 | **1.000** |
| 1024 | 4096 | 74 | 0.867 | 0.483 | 0.946 | **1.000** |
| 1024 | 4096 | 85 | 0.996 | 0.377 | 0.512 | 0.824 |
| 2048 | 1024 | 179 | 0.874 | 0.527 | 0.834 | **1.000** |
| 2048 | 1024 | 204 | 0.996 | 0.460 | 0.577 | **1.000** |

At ratio ~0.875 refine8 is 1.000 in all three cells; near the boundary
(ratio ~1.0) two of three cells reach 1.000 in 4/4 trials and the d=1024,
M=4096/K=85 cell is 0.824 with per-trial values 0.412-1.000 (one trial
0.412), so boundary behavior remains size-dependent and high-variance rather
than a sharp guarantee. Greedy degrades to 0.51-0.72 near the boundary while
refine8 stays at 0.82-1.00.

The precision follow-up uses 12 independently seeded M=256 codebooks, fixes
the role namespace, and reuses the same two capsule assignment/weight draws
across codebooks. It adds codebook-cluster bootstrap intervals and a paired
f16/i4/g4 comparison; the full protocol and results are in
[`independent_codebook_precision_frontier.md`](independent_codebook_precision_frontier.md).
The intervals therefore cover codebook variation conditional on those fixed
draws, not general capsule-sampling uncertainty.

## Reading the result honestly

1. **Below the bound** (ratio ≤ 0.875, all six cells below the bound here),
   `refine8` reached mean Top-1 **1.000** in every cell, while `single` fell
   to ~0.60–0.63 and `greedy` degraded to ~0.86–0.93 near ratio 0.875.
2. **At the boundary** (ratio ≈ 1.0) greedy and single-role decoding fall to
   ~0.45–0.61 and refinement lifts the mean to ~0.70–1.00 depending on
   dimension/codebook, with large trial-to-trial variance. Restarts recovered
   most failures in the d=512 and d=2048 cells (0.888/0.893) and rescued the
   failing trial in an additional d=1024/M=256/K=128 run; near-boundary
   behavior is not uniform across sizes.
3. **Beyond the bound** (ratio 1.125) both greedy and refined decoders
   collapse (0.33–0.59), consistent with the counting argument.
4. **Compact capsules**: i4/i8 binary frames keep the refined decoder at 1.000
   in the ratio-0.875 cell, so the wire compression is not the limiting factor
   there.
5. The earlier `K ≈ d/21` heuristic was measured with single-role decoding and
   is decoder-specific; the refined joint decoder frontier sits much closer to
   `K log2(M) ≈ 0.875 d` in this synthetic setting.

## Limitations

- Synthetic unit-unitary codebooks, uniform positive weights, no channel
  noise, 2–5 trials per cell; bootstrap CIs are coarse.
- Continuous amplitudes in the superposition are extra information beyond the
  discrete counting bound, so the bound is a heuristic guide, not a theorem.
- Refinement costs ~1.3–4.1× greedy wall-clock per capsule here and restarts
  add ~3.6–5.8× on top; per-decoder `ms_per_trial` is in the JSONL and varies
  by device.
- Does not establish capacity for natural-language embeddings, correlated real
  codebooks, or noisy channels; corroborated here only in the synthetic model.
- Near-boundary cells (ratio ≈ 1.0) are high variance; quote per-trial values
  and intervals, not only means.

## Reproduce

```bash
PYTHONPATH=src python benchmarks/decoder_counting_bound.py
PYTHONPATH=src python benchmarks/counting_bound_codebook_scaling.py
```

Results: `benchmarks/decoder_counting_bound_results.jsonl`,
`benchmarks/counting_bound_codebook_scaling_results.jsonl`.
