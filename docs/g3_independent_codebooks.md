# Independent-codebook validation of `g3` precision

Date: 2026-12-30. Script: `benchmarks/g3_independent_codebooks.py`. Raw rows:
`benchmarks/g3_independent_codebooks_results.jsonl`.

## Question

The initial `g3` study used one codebook seed and 4/6 trials per cell. Does
the 3-bit Gaussian `g3` format's size/distortion/retrieval tradeoff hold
across independently seeded unitary codebooks at moderate load (K=112,
ratio 0.875) and the heuristic counting boundary (K=128, ratio 1.0), compared
with `i4`, `g4`, and `f16`?

## Protocol

- Owner-run synthetic study, `d=1024`, `M=256`.
- 12 independently seeded unitary codebooks: seed
  `910007 + 7919 * codebook_index`.
- Role namespace seed `2026`; capsule draw seed per codebook
  `409009 + 104729 * codebook_index`; 2 capsules/cell drawn with `U(0.5,1)`
  weights and distinct codebook entries.
- Loads `K in {112, 128}` (heuristic ratios `K log2(M)/d = 0.875, 1.0`).
- Paired round-trips on each source capsule: `f16`, `i4`, `g4`, `g3`
  (`encode_ntp_bytes`/`decode_ntp_bytes`), then single-role, greedy joint,
  and `refine_passes=8` decoders.
- Per precision: mean binary frame bytes, mean transmit-vector cosine, and
  per-capsule branch Top-1. Summary means are over 12 codebook-level means;
  95% percentile bootstrap CIs use 10,000 resamples of codebook means;
  paired `g3−g4` and `g3−i4` differences resample paired codebook
  differences. Intervals are descriptive and conditional on the two capsule
  draws per codebook/load.

## Results

### Top-1 over 12 codebooks (mean [95% CI])

| K (ratio) | format | frame bytes | vector cosine | single | greedy | refine8 |
|---|---|---:|---:|---|---|---|
| 112 (0.875) | f16 | 2767.0 | 1.000000 | 0.5454 [0.529, 0.563] | 0.7641 [0.718, 0.808] | 1.0000 [1.000, 1.000] |
| 112 (0.875) | i4 | 1254.6 | 0.989795 | 0.5331 [0.514, 0.553] | 0.7303 [0.695, 0.765] | 1.0000 [1.000, 1.000] |
| 112 (0.875) | g4 | 1254.3 | 0.995196 | 0.5413 [0.524, 0.560] | 0.7537 [0.713, 0.793] | 1.0000 [1.000, 1.000] |
| 112 (0.875) | g3 | **1126.3** | 0.982655 | 0.5290 [0.513, 0.544] | 0.7013 [0.653, 0.744] | 1.0000 [1.000, 1.000] |
| 128 (1.000) | f16 | 2879.0 | 1.000000 | 0.4984 [0.480, 0.517] | 0.5394 [0.487, 0.597] | **0.8965** [0.807, 0.977] |
| 128 (1.000) | i4 | 1366.5 | 0.990266 | 0.4902 [0.471, 0.509] | 0.5065 [0.469, 0.544] | 0.8158 [0.697, 0.928] |
| 128 (1.000) | g4 | 1366.3 | 0.995174 | 0.4899 [0.470, 0.509] | 0.5127 [0.470, 0.549] | 0.8604 [0.752, 0.949] |
| 128 (1.000) | g3 | **1238.3** | 0.982556 | 0.4805 [0.467, 0.493] | 0.4899 [0.462, 0.520] | 0.7751 [0.683, 0.863] |

### Paired codebook-level differences

| K | comparison | decoder | mean delta | 95% CI |
|---:|---|---|---:|---|
| 112 | g3 − g4 | single | −1.23 pp | [−2.16, −0.07] |
| 112 | g3 − g4 | greedy | −5.25 pp | [−11.31, −0.19] |
| 112 | g3 − g4 | refine8 | 0.00 pp | [0.00, 0.00] |
| 112 | g3 − i4 | single | −0.41 pp | [−1.75, +1.00] |
| 112 | g3 − i4 | greedy | −2.90 pp | [−9.49, +3.13] |
| 112 | g3 − i4 | refine8 | 0.00 pp | [0.00, 0.00] |
| 128 | g3 − g4 | single | −0.94 pp | [−1.89, −0.03] |
| 128 | g3 − g4 | greedy | −2.28 pp | [−6.09, +1.43] |
| 128 | g3 − g4 | refine8 | **−8.53 pp** | **[−16.24, −0.23]** |
| 128 | g3 − i4 | single | −0.98 pp | [−2.51, +0.36] |
| 128 | g3 − i4 | greedy | −1.66 pp | [−4.79, +1.17] |
| 128 | g3 − i4 | refine8 | −4.07 pp | [−11.78, +2.99] |

## Interpretation

- Across 12 independent codebooks, `g3` still saves **128 B** raw frame
  versus `i4`/`g4` at these loads (1238.3 vs ~1366 B at K=128; 1126.3 vs
  ~1254 B at K=112), about 9-10% of the complete frame, and its transmit
  cosine is consistently ~0.983 versus ~0.990 for i4 and ~0.995 for g4.
- At K=112, refine8 erases the precision gap (all four formats 1.0000), but
  greedy `g3` is significantly below `g4` by 5.25 pp in this paired sample;
  `g3` should not be used with greedy-only decoding at that load if retrieval
  accuracy matters.
- At K=128, `g3` refine8 is 0.7751 versus `g4` 0.8604 (paired **−8.53 pp**
  [−16.24, −0.23]) and `i4` 0.8158 (−4.07 pp, CI includes zero). This confirms
  the boundary warning in the initial g3 study across independent codebooks:
  the wire saving comes with a measurable refined-retrieval cost near the
  counting boundary, and `f16` remains higher (0.8965).

## Caveats

Owner-run synthetic study, not independent replication; 12 codebooks and 2
capsule draws/cell conditional on fixed draws; synthetic unitary codebooks,
uniform positive weights, one `d`/`M`, no channel noise, and no learned
embeddings. Bootstrap intervals are descriptive and coarse. `g3` constants
are fixed standard-normal Lloyd-Max levels; the paired comparisons do not
establish behavior for other distributions, correlated codebooks, or
different radii; frame size excludes transport/envelope overhead beyond the
raw NTP1 frame. The heuristic counting ratio is not a theorem.

## Reproduction

```sh
PYTHONPATH=src python benchmarks/g3_independent_codebooks.py
```
