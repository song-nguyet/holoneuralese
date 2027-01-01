# Polarity diversity combined with auto/median: failure mode and `polarity_mean`

Date: 2027-01-01. Script: `benchmarks/polarity_auto_comparison.py`. Raw rows:
`benchmarks/polarity_auto_comparison_results.jsonl`.

## Question

Alternating-polarity frames (`docs/polarity_diversity.md`) align at decode so
common-mode additive noise appears with alternating signs across copies. The
hybrid `auto` combiner and fixed `median` choose values by inter-copy gaps; do
they preserve that cancellation? What should receivers use instead?

## Finding and fix

For 3 aligned copies with common component `±c` (polarities `[+,-,+]`), values
are approximately `(x+c, x-c, x+c)`. Gap-based median/auto can treat the
opposite-sign copy as an outlier and select the majority corrupted value,
destroying common-mode cancellation. This was measured in the benchmark:
at K=48, SNR 0 dB, rho=1.0, x3 alternating `mean` and `polarity_mean` reach
1.0 while `median` and `auto` drop to 0.875; at -6 dB/rho=1.0, `auto` drops
to 0.2354 versus 1.0.

Fix:

- `combine_diverse_capsules` / `decode_capsule_diverse` accept optional
  `polarities` (1/-1 per copy) and `method="polarity_mean"`.
  `polarity_mean` uses positive weights summing to 1 with zero signed sum:
  `w_plus = 1/(2*n_plus)`, `w_minus = 1/(2*n_minus)` when both signs exist
  (uniform if all same), so a common-mode component cancels exactly for any
  copy count (e.g. weights 1/4, 1/2, 1/4 for `[+,-,+]` and 1/2, 1/2 for
  `[+,-]`). It requires `polarities`; entries must be int 1/-1.
- `method="auto"` with explicit mixed `polarities` now raises `ValueError`
  instead of silently degrading; `mean`/`median` behavior is unchanged.
- CLI `decode-all` and MCP `holo_decode_all` extract `pol` from each URI
  metadata, add `diversity_method="polarity_mean"` / `--diversity-method
  polarity_mean`, pass `polarities` to the combiner, report
  `diversity_polarities`, and reject `auto` on mixed-polarity URIs.

## Protocol

`d=1024`, `M=128`, `K=48`, 10 trials/cell, compressed g3 frames, correlated
AWGN cells at SNR 0 dB (rho 0.5/0.9/1.0) and -6 dB (rho 0.9/1.0). Aligned
alternating copies have noise signs `+,-,+`. Receivers: `g3_x2_mean` (plain
x2), `g3_x3_mean_alt`, `g3_x3_median_alt`, `g3_x3_auto_alt` (auto without
polarities), `g3_x3_polarity_mean_alt` (polarities `[1,-1,1]`); per-copy
4-sigma winsorization, refine8.

## Results (mean Top-1 over 10 trials)

| SNR dB | rho | x2 mean | x3 mean alt | x3 median alt | x3 auto alt | x3 polarity_mean alt | polarity_mean − auto |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.5 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | **1.0000** | 0.00 pp |
| 0 | 0.9 | 1.0000 | 1.0000 | 0.9729 | 1.0000 | **1.0000** | 0.00 pp |
| 0 | 1.0 | 1.0000 | 1.0000 | 0.8750 | 0.8750 | **1.0000** | **+12.50 pp** |
| -6 | 0.9 | 1.0000 | 1.0000 | 0.2854 | 0.7562 | **1.0000** | **+24.38 pp** |
| -6 | 1.0 | 1.0000 | 0.9979 | 0.2354 | 0.2354 | **1.0000** | **+76.46 pp** |

## Caveats

Owner-run synthetic simulation, 10 trials/cell, one d/M/K/seed, only
correlated AWGN cells; not RF data or independent replication. `polarity_mean`
still requires correct polarity metadata (unauthenticated CRC-only on bare
frames; use AEAD when integrity matters), unique nonces for AEAD, and the
assumption that common-mode noise is additive with the sign relation captured
by frame polarity; phase-rotated/non-additive noise is not covered. Balanced
odd-copy weights have slightly higher independent-noise variance than uniform
mean (e.g. 0.375 vs 0.333 for 3 copies); use `polarity_mean` for
common-mode-risk channels or even copy counts where weights equal uniform mean.
See `docs/polarity_diversity.md` for the base study and failure modes.

## Reproduction

```sh
PYTHONPATH=src python benchmarks/polarity_auto_comparison.py
```
