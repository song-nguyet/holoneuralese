# Operating envelope and failure modes of the g3 diversity receiver

Date: 2026-12-31. Script: `benchmarks/g3_diversity_envelope.py`. Raw rows:
`benchmarks/g3_diversity_envelope_results.jsonl`.

## Question

The flagship g3 repetition-diversity receiver (`docs/g3_diversity_receiver.md`)
sends 2 or 3 low-bit g3 copies, winsorizes each copy, and combines them with
mean/median. Where does that gain break down? This stress test measures four
axes at `d=1024`, `M=128`, `K=48`, 15 trials/cell, `refine_passes=8`,
per-copy 4-sigma winsorization:

- **A. Burst length sweep**: length `L in {1,4,16,32,64,128,256}` at 12× RMS,
  independent burst positions per copy.
- **B. Burst amplitude sweep**: `L=64`, amplitude in `{2,4,8,12,20,40}× RMS`.
- **C. Correlated AWGN** at SNR 0 dB: copy noise correlation `rho in
  {0,0.5,0.9,1.0}` via `sqrt(rho)*common + sqrt(1-rho)*independent`.
- **D. Overlapping bursts**: `L=64` at 12× RMS; copies 2/3 share 0%, 50%, or
  100% of copy 1's burst interval and coherent sign pattern.

Receivers: `f16_x1`, `g3_x1`, `g3_x2_mean`, `g3_x3_median`. Repeated-frame wire
sizes are unchanged from the flagship raw-frame study (K=48: f16 2855 B,
g3 1215 B, x2 2430 B, x3 3645 B). Losslessly zlib-compressed frames lower
these totals to f16 2151 B, g3 637 B, x2 1274 B, x3 1911 B (same decoded
vectors); see [`g3 diversity wire`](g3_diversity_wire.md).

## Results

### A. Burst length (amplitude 12× RMS, independent bursts)

| L | f16 ×1 | g3 ×1 | g3 ×2 mean | g3 ×3 median |
|---:|---:|---:|---:|---:|
| 1 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 4 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 16 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 32 | 0.9958 | 0.9986 | **1.0000** | **1.0000** |
| 64 | 0.6806 | 0.8181 | **0.9639** | **1.0000** |
| 128 | 0.2056 | 0.1236 | **0.3694** | **0.8361** |
| 256 | 0.0486 | 0.0542 | **0.1972** | **0.6611** |

At 128/256-sample bursts, `f16`/`g3` single copies largely collapse, while the
three-copy median still recovers a substantial fraction of branches (high
per-trial variance; see JSONL). Gain is negligible at L≤16 because per-copy
winsorization already saturates those channels at K=48.

### B. Burst amplitude (L=64, 12× RMS reference)

| amplitude × RMS | f16 ×1 | g3 ×1 | g3 ×2 mean | g3 ×3 median |
|---:|---:|---:|---:|---:|
| 2 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 4 | 0.9514 | 0.9444 | **0.9972** | **0.9986** |
| 8 | 0.6597 | 0.7931 | **0.9528** | **0.9972** |
| 12 | 0.5931 | 0.6792 | **0.8944** | **0.9986** |
| 20 | 0.6597 | 0.7833 | **0.9639** | **1.0000** |
| 40 | 0.6861 | 0.7917 | **0.9431** | **0.9972** |

The single f16 curve is non-monotonic across amplitudes because MAD clipping
and joint decoding interact; diversity remains high across the tested range.

### C. Correlated AWGN at SNR 0 dB

| noise correlation rho | f16 ×1 | g3 ×1 | g3 ×2 mean | g3 ×3 median | x2 − f16 |
|---:|---:|---:|---:|---:|---:|
| 0.0 | 0.9194 | 0.8944 | **1.0000** | **1.0000** | +8.06 pp |
| 0.5 | 0.8944 | 0.8458 | **0.9556** | **0.9708** | +6.11 pp |
| 0.9 | 0.8958 | 0.8542 | 0.8458 | 0.8625 | **−5.00 pp** |
| 1.0 | 0.8889 | 0.8639 | 0.8639 | 0.8639 | **−2.50 pp** |

**Failure mode:** highly correlated copy noise eliminates diversity gain. At
rho=1 all g3 copies are identical, so mean/median equals g3×1 and the 3-bit
quantization distortion makes it slightly worse than f16 (−2.5 pp at rho=1);
at rho=0.9 the copies add little independent information and still trail f16
(−5 pp for x2, −3.3 pp for x3 median). Diversity must be paired with genuinely
independent channel realizations.

### D. Overlapping 64-sample bursts (12× RMS)

| overlap fraction | f16 ×1 | g3 ×1 | g3 ×2 mean | g3 ×3 median |
|---:|---:|---:|---:|---:|
| 0.0 (independent) | 0.6931 | 0.8236 | **0.9458** | **1.0000** |
| 0.5 (coherent half-overlap) | 0.6764 | 0.7944 | **0.9528** | **1.0000** |
| 1.0 (identical coherent bursts) | 0.6514 | 0.7056 | 0.7056 | 0.7056 |

At 100% coherent overlap all three copies carry the same corrupted vector;
x2 and x3 reduce exactly to g3×1 (0.7056), so median/mean diversity gives no
benefit. At 50% shared corruption, per-copy winsorization leaves enough
majority-clean coordinates that x3 median still reaches 1.0 in this sample.

## Practical guidance

- Use `g3 ×2 mean` as the bandwidth-first option when copies experience
  independent channels and the expected corruption is AWGN or moderate bursts.
- Use `g3 ×3 median` when long bursts (L≥64) dominate and slightly more bytes
  are acceptable; it is strongest on long/strong bursts.
- Do **not** use repetition diversity when copy channels are strongly
  correlated (rho≳0.9) or when identical coherent bursts hit multiple copies;
  fall back to single-copy f16/g4 or channel coding with interleaving.
- Sparse impulse/16-sample bursts at K=48 already saturate after per-copy
  winsorization; diversity is not needed there.

## Follow-up: hybrid auto combiner

`method="auto"` (`docs/auto_diversity_combiner.md`,
`benchmarks/auto_diversity_combiner.py`) selects mean except at coordinates
with an extreme inter-copy gap (median), matching the better fixed combiner on
7/8 tested cells (15 trials/cell): mean's +9.0/+14.9 pp at AWGN -10/-6 dB and
median's +20.4/+25.6 pp at L=256/128 bursts, with one -0.28 pp L=64 burst
difference; coherent overlap stays 0.8542.

## Follow-up: alternating-polarity diversity

A follow-up (`benchmarks/polarity_diversity.py`,
`docs/polarity_diversity.md`) adds an optional `polarity=-1` NTP1 metadata tag
and `encode_diversity_frames(..., alternate_polarity=True)`. Encoding odd
copies with the negated vector and applying the recorded sign at decode flips
the sign of common-mode additive noise on those copies, so x2 mean cancels it.
At K=48, correlated AWGN rho=0.9/1.0 at 0 dB rose 0.8778/0.8472 → 1.0000/1.0000
and at -6 dB 0.1972/0.2264 → 1.0000/1.0000; identical coherent bursts rose
0.8375 → 1.0000. An anti-correlated-pair control degrades 1.0000 → 0.8833, so
this is a channel-matched mitigation, not a universal fix; costs ~6.5–8.7 B
per compressed g3 frame.

## Caveats

Owner-run synthetic stress test on one Android/Termux VM, 15 trials/cell, one
`d`/`M`/`K`/seed, unit weights; not independent replication, not RF traces, not
a standard FEC comparison. Correlated-channel constructions are simple
Gaussian/burst models chosen to expose failure modes, not measured channel
statistics. Per-trial variance is large at long bursts and high correlation
(raw per-trial values in JSONL). Wire bytes count repeated complete frames and
latency scales with copies. Results should not be generalized without
re-running on target channel distributions.

## Reproduction

```sh
PYTHONPATH=src python benchmarks/g3_diversity_envelope.py
```
