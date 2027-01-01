# Rank-truncated regularized CCA bridge

Date: 2027-01-01. Script: `benchmarks/cca_bridge.py`. Raw rows:
`benchmarks/cca_bridge_results.jsonl`.

## Question

The repository's real-embedding studies use paired-anchor CCA inside benchmark
scripts, but the library only shipped the orthogonal Procrustes bridge. Can a
general reusable `CCAHeterogeneousBridge` expose regularized, rank-truncated
canonical subspaces with the same padding/validation conventions as
`ProcrustesHeterogeneousBridge`, and when does it help on synthetic paired
spaces with receiver nuisance?

## Change (`src/holoneuralese/cca_bridge.py`)

- New `CCAHeterogeneousBridge.fit(anchors_sender, anchors_receiver, d_bus=None,
  *, rank=None, shrinkage=0.05, sample_weight=None)`.
  - Anchor rows are zero-padded to `d_bus` (default `max(d_a, d_b)` rounded up
    to even) and row-normalized like the Procrustes bridge, then centered.
  - Source/target covariances (averaged over the weight sum) are ridge
    regularized with `shrinkage * trace(cov) / d_bus * I`; `shrinkage` must be
    finite nonnegative.
  - The whitened cross-covariance is SVD-decomposed; the leading `rank`
    directions are kept. `rank` defaults to `min(n, d_sender, d_receiver)` and
    must be an integer in `[1, min(n, d_sender, d_receiver)]`.
  - Optional positive finite `sample_weight` matches the anchor rows; uniform
    weights reproduce the unweighted fit.
- `sender_to_bus(h_sender)` and `receiver_to_bus(h_receiver)` project input(s)
  into the same `d_bus`-wide normalized canonical bus (first `rank` canonical
  coordinates, rest zero). Single-vector and batch inputs are supported.
- `canonical_correlations` records the descending singular-value spectrum of
  the regularized whitened cross-covariance (length `d_bus`), plus fitted
  means and bases on the dataclass. Invalid inputs, unfitted use and
  zero-variance anchors raise `ValueError`.

## Protocol

Synthetic paired-anchor scenario with a shared latent of dimension 16 in the
first coordinates and independent receiver nuisance energy in the remaining
coordinates. Sender rows are normalized `[latent, 0.2 * noise]`; receiver rows
are normalized `([latent, 1.0 * noise] @ Q)` for a random orthogonal `Q`.
`d ∈ {48, 64}`, `n ∈ {64, 128, 256}` paired anchors, 256 held-out pairs,
10 seeded trials per cell, CCA `rank=16`, `shrinkage=0.05`, compared with
centered orthogonal Procrustes. Evaluation reports mean cosine between the
mapped sender/receiver test pairs (Procrustes via `sender_to_bus` then
`bus_to_receiver`; CCA via `sender_to_bus` and `receiver_to_bus`).

## Results

| d | anchors | centered Procrustes cosine | CCA cosine | CCA gain | mean top-16 canonical corr |
|---:|---:|---:|---:|---:|---:|
| 48 | 64 | 0.4450 | **0.9469** | +0.5019 | 0.9608 |
| 48 | 128 | 0.4927 | **0.9906** | +0.4979 | 0.9594 |
| 48 | 256 | 0.5187 | **0.9969** | +0.4782 | 0.9594 |
| 64 | 64 | 0.3506 | **0.8580** | +0.5075 | 0.9688 |
| 64 | 128 | 0.3976 | **0.9791** | +0.5815 | 0.9638 |
| 64 | 256 | 0.4266 | **0.9944** | +0.5679 | 0.9618 |

## Interpretation and caveats

- In this synthetic nuisance design, rank truncation filters independent
  receiver noise directions that consume Procrustes capacity; CCA gains
  +0.47–0.58 cosine points. This is a controlled sanity check of the fitted map,
  not evidence that CCA is universally better.
- The existing real-embedding protocol results are mixed and rank/domain
  dependent: SST-2/E5 r=128 failed while r=32 helped, and a Banking77-fitted
  r=32 adapter did not materially transfer to SST-2/E5. Rank, shrinkage and
  anchor quality must be selected on held-out data; whitening can amplify noise.
- All numbers are synthetic owner-run measurements with one nuisance
  parameterization and 10 trials per cell, not independent replication or a
  guarantee for real models. Evaluation cosines normalize projected vectors;
  they are alignment measurements, not probabilities.

## Reproduction

```sh
PYTHONPATH=src python benchmarks/cca_bridge.py
```
