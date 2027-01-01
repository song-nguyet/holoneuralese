# Hybrid auto diversity combiner: mean vs median per coordinate

Date: 2027-01-01. Script: `benchmarks/auto_diversity_combiner.py`. Raw rows:
`benchmarks/auto_diversity_combiner_results.jsonl`.

## Question

Fixed g3×3 diversity mean is best under AWGN (lower variance) while median is
best under sparse/long bursts (rejects outlier copies); the envelope study
showed clear failure modes for each fixed choice. Can a simple coordinate-wise
hybrid pick the better combiner without knowing the channel type?

## Method (`src/holoneuralese/channel_robust.py`)

- `combine_diverse_capsules(capsules, method="auto", auto_gap_factor=8.0)` and
  `decode_capsule_diverse(..., method="auto", auto_gap_factor=8.0)` add an
  `auto` combiner (after optional per-copy winsorization).
- For `r >= 3` copies: compute the sorted values at each coordinate, their
  adjacent gaps, the global median gap across all coordinates/copies, and the
  largest gap at each coordinate. Where `max_gap > auto_gap_factor *
  median_gap`, use the coordinate-wise **median**; otherwise use the **mean**.
  For `r < 3`, `auto` reduces to mean (median equals mean for two copies).
- `auto_gap_factor` defaults to 8.0 and must be finite/positive. CLI
  `decode-all --diversity-method auto --auto-gap-factor 8` and MCP
  `holo_decode_all` (`diversity_method="auto"`, `auto_gap_factor`) expose the
  same path; invalid factors are rejected.
- Wire bytes are unchanged versus mean/median (same transmitted copies); only
  the receiver-side combiner changes.

## Protocol

`d=1024`, `M=128`, `K=48`, three g3 copies, per-copy 4-sigma winsorization,
`refine_passes=8`, 15 trials/cell, seed `20300102` with per-cell/trial offsets
independent of the earlier envelope benchmark (so numbers are a separate run,
not paired with those tables). Receivers: `f16_x1`, `g3_x3_mean`,
`g3_x3_median`, `g3_x3_auto8` (`auto_gap_factor=8.0`). Cells cover independent
and rho=0.5 AWGN at 0 dB, independent AWGN at -6/-10 dB, independent 12×RMS
bursts of L=64/128/256, and identical coherent L=64 bursts (overlap=1.0).

## Results (mean Top-1 over 15 trials)

| cell | f16×1 | g3×3 mean | g3×3 median | g3×3 auto | auto−mean | auto−median |
|---|---:|---:|---:|---:|---:|---:|
| AWGN 0 dB, rho=0.0 | 0.9000 | 1.0000 | 0.9986 | **1.0000** | +0.00 pp | +0.14 pp |
| AWGN 0 dB, rho=0.5 | 0.9375 | 0.9875 | 0.9778 | **0.9875** | +0.00 pp | +0.97 pp |
| AWGN -6 dB, rho=0.0 | 0.2069 | 0.6375 | 0.4889 | **0.6375** | +0.00 pp | +14.86 pp |
| AWGN -10 dB, rho=0.0 | 0.0681 | 0.2472 | 0.1569 | **0.2472** | +0.00 pp | +9.03 pp |
| burst L=64, 12×RMS | 0.7000 | 1.0000 | 0.9972 | 0.9972 | -0.28 pp | +0.00 pp |
| burst L=128, 12×RMS | 0.2042 | 0.4597 | 0.7153 | **0.7153** | +25.56 pp | +0.00 pp |
| burst L=256, 12×RMS | 0.0444 | 0.1847 | 0.3889 | **0.3889** | +20.42 pp | +0.00 pp |
| burst L=64, overlap=1.0 | 0.6486 | 0.8542 | 0.8542 | 0.8542 | +0.00 pp | +0.00 pp |

## Interpretation

- `auto` matches the better fixed mean/median cell mean on 7 of 8 cells, with
  a single -0.28 pp difference on independent L=64 bursts (finite-trial
  variation; both are near saturation there). It preserves mean's +9.0 to
  +14.9 pp advantage at low-SNR AWGN while capturing median's +20.4 to
  +25.6 pp advantage on long bursts.
- Coherent identical bursts hit every copy equally, so no per-coordinate
  combiner can recover them (mean=median=auto=0.8542 here); alternating
  polarity or channel coding is needed for common-mode corruption.
- `auto` is a heuristic gap detector, not a learned channel classifier; the
  factor 8.0 was fixed before running this benchmark on these synthetic cells
  and was not tuned per cell. False switches to median can happen at some
  coordinates (e.g. the L=64 cell).

## Caveats

Owner-run synthetic study on one host, 15 trials/cell, one dimension/codebook/
seed, unit weights, three copies, simple Gaussian/burst models; not independent
replication, not RF/channel-trace data, and no validation on real channel
distributions or other copy counts/factors. `auto` does not create information
when noise is common to all copies, cannot recover beyond the fixed combiner's
input copies, and adds only receiver-side operator cost. Reports Top-1 on
synthetic unitary-codebook capsules, not a system guarantee.

## Reproduction

```sh
PYTHONPATH=src python benchmarks/auto_diversity_combiner.py
```
