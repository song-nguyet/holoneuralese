# Robust (trimmed) CCA bridge

Date: 2027-01-01. Script: `benchmarks/robust_cca_bridge.py`. Raw rows:
`benchmarks/robust_cca_bridge_results.jsonl`.

## Question

The rank-truncated `CCAHeterogeneousBridge` improves alignment when receiver
rows have independent nuisance directions, but corrupted paired anchors can
distort the whitened cross-covariance. Does iterative residual trimming
(`robust=True`) recover alignment under synthetic anchor poisoning, and what
does it cost on clean anchors?

## Change (`src/holoneuralese/cca_bridge.py`)

- `CCAHeterogeneousBridge.fit(..., robust=False, trim_fraction=0.25,
  trim_iters=4)` adds opt-in iterative trimming. Each pass maps anchors with
  the current fit and ranks residuals `1 - <sender_bus, receiver_bus>`, keeps
  the best `1 - trim_fraction` fraction of rows (at least `rank` rows), and
  refits means, regularized covariances and canonical bases on the kept rows.
- Validation: `robust` must be a bool; `trim_fraction` finite in `[0, 1)`;
  `trim_iters` a nonnegative int. Outlier selection is unweighted; optional
  `sample_weight` values are subset to kept rows. Default behavior is
  unchanged. The fitted dataclass records `robust` and `inlier_fraction`.
- Disabling trimming (`trim_fraction=0` or `trim_iters=0`) and cases where
  `rank` forces no rows to be dropped reproduce the plain fit.

## Protocol

Same synthetic shared-latent nuisance setup as `benchmarks/cca_bridge.py`:
latent dimension 16, sender nuisance 0.2, receiver nuisance 1.0, random
orthogonal receiver rotation, row-normalized anchors. `d ∈ {64, 128}`,
`2*d` anchors, 256 held-out pairs, 10 seeded trials per cell, CCA `rank=16`,
`shrinkage=0.05`. A poisoned fraction (0, 0.2, 0.3) of receiver anchors is
replaced by random unit vectors before fitting. Evaluation reports mean cosine
between mapped sender/receiver test pairs.

## Results

| d | poison | plain CCA cosine | robust CCA cosine | robust − plain | inlier fraction |
|---:|---:|---:|---:|---:|---:|
| 64 | 0.0 | 0.9814 | 0.9538 | −0.0277 | 0.75 |
| 64 | 0.2 | 0.6987 | **0.9366** | **+0.2379** | 0.75 |
| 64 | 0.3 | 0.5869 | **0.8260** | **+0.2391** | 0.75 |
| 128 | 0.0 | 0.9746 | 0.9399 | −0.0347 | 0.75 |
| 128 | 0.2 | 0.6491 | **0.9171** | **+0.2680** | 0.75 |
| 128 | 0.3 | 0.5015 | **0.7551** | **+0.2536** | 0.75 |

## Interpretation and caveats

- At 20–30% synthetic poison, trimming gains +23.8 to +26.8 cosine points over
  plain CCA. On clean anchors it costs −2.8 to −3.5 points because trimming
  discards some clean anchors; this is an explicit robustness trade-off, not a
  default. It matches the qualitative pattern seen for trimmed Procrustes.
- Poisoned rows are random unit vectors and trimming uses the same paired
  canonical residual; adversarially consistent poison, real embeddings,
  mis-specified rank/shrinkage and hyperparameter tuning are not evaluated.
  Results are synthetic owner-run measurements with 10 trials per cell, not
  independent replication or a safety guarantee.

## Reproduction

```sh
PYTHONPATH=src python benchmarks/robust_cca_bridge.py
```
