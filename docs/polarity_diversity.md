# Alternating-polarity g3 diversity: cancelling common-mode noise

Date: 2027-01-01. Script: `benchmarks/polarity_diversity.py`. Raw rows:
`benchmarks/polarity_diversity_results.jsonl`.

## Question

The g3 diversity envelope (`docs/g3_diversity_envelope.md`) showed a clear
failure mode: when copy noise is strongly correlated across retransmissions
(`rho -> 1`) or a coherent burst hits every copy with the same sign, plain
mean/median repetition diversity loses its gain. Can a sign flip on alternate
copies turn that common-mode noise into a cancellation opportunity without
changing the decoded signal?

## API and wire format

- `encode_ntp_bytes(capsule, ..., polarity=-1)` and
  `encode_ntp_uri(..., polarity=-1)` encode the negated vector and add
  `"pol": -1` to the NTP1 metadata. Default `polarity=1` is unchanged and adds
  no metadata key.
- `decode_ntp_bytes` / `decode_ntp_uri` validate `pol in {-1, 1}` and apply the
  recorded sign back, so decoded capsules always align to the original vector
  while additive channel noise on a negated copy changes sign.
- `encode_diversity_frames(capsule, copies=..., bits="g3", compress=True,
  alternate_polarity=True)` alternates `+` / `-` frames
  (`+,-,+,-,...`). `decode_diversity_frames` returns aligned capsules and
  metadata (`meta["pol"] == -1` on negative copies).
- Quantizers are symmetric (checked exactly for `f16`, `f32`, `i4`, `i8`,
  `g4`, `g3` in tests); the negative frame decodes to the same aligned vector
  as the positive frame. `normalize_ntp_bytes` / `ntp_bytes_to_uri` preserve
  the `pol` metadata without re-quantizing.
- Cost: the negative-frame metadata adds about **6.5–8.7 bytes per compressed
  g3 frame** in this study (mean pos 639.1–641.4 B, neg 646.6–649.6 B at
  K=48); x2 alternating total is ~1286–1290 B versus ~1278–1283 B for plain
  x2, still ~0.60× one f16-zlib frame (2151 B).

## CLI and MCP exposure

```sh
holoneuralese diversity-frames --uri "ntp1://..." --copies 4 \
  --alternate-polarity --out-dir copies
holoneuralese decode-all --uri "ntp1://copy0..." --uri "ntp1://copy1..." \
  --concepts alpha,beta,gamma
```

- CLI `diversity-frames` encodes 1–64 repetition-diversity copies (default
  g3 + zlib, optional `--alternate-polarity`, optional `--out-dir` writing
  `copy_XXX.uri`) and returns JSON including `ntp_uris`, per-frame bytes, and
  `polarity_pattern`. CLI `decode-all` accepts repeated `--uri` copies and
  combines them with `--diversity-method mean|median` and
  `--winsorize-each-sigma` (default 4.0) before joint decoding.
- MCP `holo_diversity_frames` takes `ntp_uri`, optional `copies` (1–64,
  default 3), `bits` (default `"g3"`), `compress`, `alternate_polarity`, and
  returns `ntp_uris` plus per-frame byte sizes and polarity pattern. Pass
  those `ntp_uris` to `holo_decode_all` with `ntp_uris`; decoded capsules are
  already polarity-aligned, so the existing diversity combiner handles
  alternating frames.
- Library helper `combine_diversity_frames(frames, method=..., ...)` accepts
  the `(capsule, metadata)` pairs returned by `decode_diversity_frames`,
  extracts `pol` metadata, and delegates to `combine_diverse_capsules` (so
  `polarity_mean` balances mixed signs and `auto` raises on them).
- Polarity remains a channel-matched mitigation: CLI/MCP do not estimate the
  channel correlation sign; callers choose `alternate_polarity` for expected
  positive common-mode correlated noise (see the anti-correlated control
  above).
- Important combiner interaction: `auto`/`median` are **not polarity-aware**
  for mixed-sign copies (gap-based selection can choose the majority
  corrupted value). Use `method="polarity_mean"` with `polarities` (balanced
  weights `1/(2*n_plus)`, `1/(2*n_minus)`) — CLI/MCP auto-extract NTP1 `pol`
  metadata and reject `auto` on mixed-polarity URIs. Measured failure/fix:
  [`polarity auto comparison`](polarity_auto_comparison.md)
  (`benchmarks/polarity_auto_comparison.py`).

## Protocol

`d=1024`, `M=128` unit-unitary codebook (`seed=20300102`),
`K=48`, 15 trials/cell, `refine_passes=8`, per-copy 4-sigma winsorization,
mean/median coordinate combining on decoded aligned capsules.

- **Correlated AWGN**: copy noise is
  `sigma * (sqrt(rho)*common + sqrt(1-rho)*independent)` as in the envelope
  study, at SNR 0 dB (`rho in {0, 0.5, 0.9, 1.0}`) and -6 dB
  (`rho in {0.9, 1.0}`). Alternating copies align noise to
  `+n0, -n1, +n2`; x2 mean cancels the common component exactly and leaves
  variance `(1-rho)/2 * sigma^2` (vs `(1+rho)/2 * sigma^2` for plain x2 mean).
- **Coherent burst overlap**: `L=64` at 12× RMS; copy 0 sees the full burst,
  copies 1/2 share 50% or 100% of the interval/sign. Polarity flips the
  aligned noise sign on odd copies.
- **Negative control (anti-correlated pair)**: copy noise is `n, -n`;
  plain x2 mean cancels it while alternating polarity reinforces it.

Receivers: `f16_x1`, `g3_x1`, `g3_x2_mean`, `g3_x2_mean_alt`,
`g3_x3_median`, `g3_x3_mean_alt`.

## Results (mean Top-1 over 15 trials)

| cell | f16 x1 | g3 x1 | g3 x2 mean | g3 x2 alt | g3 x3 median | g3 x3 mean alt | alt x2 − base x2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| AWGN 0 dB, rho=0.0 | 0.9167 | 0.8667 | 1.0000 | 0.9972 | 0.9986 | 1.0000 | -0.28 pp |
| AWGN 0 dB, rho=0.5 | 0.8903 | 0.8208 | 0.9556 | 1.0000 | 0.9667 | 1.0000 | +4.44 pp |
| AWGN 0 dB, rho=0.9 | 0.9139 | 0.8347 | 0.8778 | 1.0000 | 0.8806 | 1.0000 | +12.22 pp |
| AWGN 0 dB, rho=1.0 | 0.9181 | 0.8472 | 0.8472 | 1.0000 | 0.8472 | 1.0000 | +15.28 pp |
| AWGN -6 dB, rho=0.9 | 0.1819 | 0.1972 | 0.1972 | 1.0000 | 0.2139 | 0.9986 | +80.28 pp |
| AWGN -6 dB, rho=1.0 | 0.2278 | 0.2264 | 0.2264 | 1.0000 | 0.2264 | 1.0000 | +77.36 pp |
| burst L=64, 12× RMS, overlap=0.5 | 0.6889 | 0.7986 | 0.9625 | 1.0000 | 0.9986 | 1.0000 | +3.75 pp |
| burst L=64, 12× RMS, overlap=1.0 | 0.6764 | 0.8375 | 0.8375 | 1.0000 | 0.8375 | 1.0000 | +16.25 pp |
| anti-correlated pair, SNR 0 dB | 0.8708 | 0.8833 | **1.0000** | 0.8833 | 0.8833 | 0.8833 | **-11.67 pp** |

## Interpretation

- Alternating polarity turns the previously documented correlated-noise
  failure mode into a gain: at SNR 0 dB and rho=0.9/1.0, `g3_x2_mean_alt`
  reaches 1.0000 vs 0.8778/0.8472 for plain x2 mean (+12.2/+15.3 pp). At
  -6 dB and rho=0.9/1.0 it reaches 1.0000 vs 0.1972/0.2264 (+80.3/+77.4 pp),
  because the common component is removed entirely and only the smaller
  independent part remains. Coherent identical bursts also improve
  (0.8375 → 1.0000 at 100% overlap).
- For independent noise (rho=0) the two schemes have the same noise
  distribution; the -0.28 pp difference here is fixed-seed Monte Carlo
  variation. Odd-copy x3 mean leaves a 1/3 residual common component; it is
  still strong here but does not cancel exactly.
- The anti-correlated control fails as expected: plain x2 mean cancels
  `(n, -n)` to 1.0000 while alternating polarity reinforces it (0.8833,
  -11.67 pp). Polarity is therefore a channel-matched technique, not a
  universal improvement.
- Median with alternating polarity is not recommended: at each coordinate it
  can select one sign of the common component instead of cancelling it; this
  report uses mean for alternating receivers.

## Caveats

Owner-run synthetic study on one Android/Termux VM, 15 trials/cell, one
`d/M/K/seed`, unit weights, and a simple common-plus-independent Gaussian or
coherent additive-burst model. It is not RF/channel-trace data, not
independent replication, and does not cover phase-rotated/delayed common
interference, oscillator drift, or non-additive channel distortions where
sign flipping may not cancel. The negative control is a two-copy
anti-correlated pair construction (`n, -n`), not a physical three-way
covariance. Polarity relies on the receiver trusting the NTP1 `pol` metadata;
CRC32 catches accidental corruption but is not authentication (an attacker who
can rewrite frames can also rewrite `pol`). Even copy counts plus mean give
exact common-mode cancellation; odd counts leave a `1/copies` residual.
Reported accuracy is Top-1 on synthetic unitary-codebook capsules, not a
system-level guarantee.

## Reproduction

```sh
PYTHONPATH=src python benchmarks/polarity_diversity.py
```
