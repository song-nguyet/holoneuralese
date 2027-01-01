# Weighted orthogonal Procrustes bridge option

Date: 2027-01-01. Script: `benchmarks/weighted_procrustes_bridge.py`. Raw rows:
`benchmarks/weighted_procrustes_bridge_results.jsonl`.

## Question

`ProcrustesHeterogeneousBridge.fit` fits an orthogonal rotation on paired
normalized anchors. When anchor confidence varies (for example, corrupted or
noisy correspondences), can positive per-anchor weights downweight low-trust
anchors without switching to iterative trimming? Does it compose with
`center=True` and `robust=True`?

## Change (`src/holoneuralese/procrustes_bridge.py`)

- `fit(..., sample_weight=None)` accepts an optional 1-D sequence of `n`
  positive finite weights matching the anchor rows. Rejects wrong shape/length,
  non-finite values, zero/negative weights, booleans and non-array scalars with
  `ValueError`.
- The weighted cross-covariance is `(A_pad * w[:, None]).T @ B_pad`; with
  `center=True`, source and target means are weighted means; `alignment_cosine`
  is the weighted average of per-anchor cosines.
- With `robust=True`, trimmed iterations refit on the kept anchors and their
  weights; outlier selection remains based on the unweighted per-anchor
  residual.
- Uniform weights reproduce the unweighted fit and mapping (up to floating
  point tolerance). Default behavior is unchanged.

## Protocol

Same synthetic orthogonal ground-truth setup as
`benchmarks/robust_procrustes_bridge.py`: `d ∈ {64, 128}`, `2*d` anchors,
Gaussian noise 0.03, 256 held-out pairs, 10 seeded trials per cell. Corrupted
target anchors are random unit vectors replacing the first `poison` fraction
of rows. The benchmark gives corrupted anchors weight `0.05` and clean anchors
weight `1.0` (oracle weights), and compares plain, weighted, and
weighted+trimmed fits. Evaluation maps held-out sender rows through the fitted
rotation, renormalizes, and reports mean cosine against normalized targets.

## Results

| d | poison | plain cosine | weighted cosine | weighted+robust cosine |
|---:|---:|---:|---:|---:|
| 64 | 0.0 | 0.9633 | 0.9633 | 0.9578 |
| 64 | 0.2 | 0.8240 | **0.9587** | 0.9572 |
| 64 | 0.3 | 0.7257 | **0.9541** | 0.9554 |
| 128 | 0.0 | 0.9279 | 0.9279 | 0.9163 |
| 128 | 0.2 | 0.7848 | **0.9198** | 0.9166 |
| 128 | 0.3 | 0.6915 | **0.9105** | 0.9119 |

## Interpretation and caveats

- Under oracle downweighting (`0.05` vs `1.0`), held-out cosine rose by +13.5
  to +21.9 points at 20–30% poison in these synthetic cells, matching or
  slightly exceeding trimmed-Procrustes in this setup while matching the plain
  fit on clean anchors (trimmed fit costs ~0.6–1.2 points there).
- This benchmark **assumes the corrupted anchors are known** to assign weights.
  It does not validate automatic poison detection, learned reliability scores,
  or robustness to adversarially chosen low-weight-consistent anchors. Real
  embeddings, score calibration and misweighted anchors are not evaluated, and
  results are synthetic owner-run measurements with 10 trials per cell, not
  independent replication or a safety guarantee.

## Reproduction

```sh
PYTHONPATH=src python benchmarks/weighted_procrustes_bridge.py
```
