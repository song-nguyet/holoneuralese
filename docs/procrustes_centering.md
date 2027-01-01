# Centered orthogonal Procrustes bridge option

Date: 2027-01-01. Script: `benchmarks/procrustes_centering.py`. Raw rows:
`benchmarks/procrustes_centering_results.jsonl`.

## Question

`ProcrustesHeterogeneousBridge.fit` previously fit an orthogonal rotation on
per-row normalized padded anchors (`A_pad @ W ≈ B_pad`). When sender and
receiver representations have different mean offsets, an uncentered orthogonal
fit can be biased by the mean. Does a Kabsch-style centered fit in padded bus
coordinates improve held-out alignment?

## Change (`src/holoneuralese/procrustes_bridge.py`)

- `fit(..., center=False)` adds optional centering (default unchanged).
  With `center=True`, anchor rows are padded/normalized, source and target
  means are computed in bus coordinates, and the orthogonal rotation is fit on
  the centered anchors `(A_pad - mean_A) @ W ≈ (B_pad - mean_B)`.
- `sender_to_bus` applies `normalize((a_pad - source_mean) @ W + target_mean)`;
  `bus_to_receiver` still truncates/renormalizes as before.
- With `robust=True`, means and rotation are refit on kept anchors each
  trimming iteration; residuals use the full anchor set mapped with current
  parameters.
- Dataclass stores `center`, `source_mean`, `target_mean`; `center` must be a
  bool. Uncentered behavior is unchanged.

## Protocol

`d=64`, 128 training anchors, 256 held-out pairs, 5 seeds per shift cell,
Gaussian noise 0.03, orthogonal ground-truth rotation. Sender rows are
normalized `latent + shift_s`; target rows are normalized
`normalize(latent @ Q) + target_shift + noise` with `target_shift =
-0.7 * shift`; `shift ∈ {0, 0.5, 1.0, 2.0}`. Evaluation maps held-out sender
rows through `sender_to_bus` then `bus_to_receiver` and reports mean cosine
against normalized target rows.

## Results

| mean shift | uncentered cosine | centered cosine | centered − uncentered |
|---:|---:|---:|---:|
| 0.0 | 0.9629 | 0.9624 | **−0.05 pp** |
| 0.5 | 0.7007 | **0.9050** | **+20.43 pp** |
| 1.0 | 0.8123 | **0.8983** | **+8.60 pp** |
| 2.0 | 0.9287 | **0.9442** | **+1.55 pp** |

## Interpretation and caveats

- Centering substantially improves alignment under nonzero mean shifts
  (+8.6 to +20.4 pp at shifts 0.5/1.0) and is near-neutral on unshifted
  anchors (−0.05 pp here). The non-monotonic uncentered curve across shifts is
  a quirk of row normalization plus shift geometry, not a general property.
- Centering in this bridge occurs **in padded/normalized bus coordinates**;
  it is not identical to the raw-embedding centered Procrustes protocol used
  in the learned-embedding studies (`benchmarks/geometry_aware_cross_model_ood.py`).
  Results are synthetic with orthogonal ground truth, one dimension/anchor
  count/rotation design and 5 seeds; no real embedding-model evaluation or
  independent replication. Centering is opt-in because real representations
  may have meaningful nonzero means, and robust+centered behavior on real
  poisoned anchors is not validated here.

## Reproduction

```sh
PYTHONPATH=src python benchmarks/procrustes_centering.py
```
