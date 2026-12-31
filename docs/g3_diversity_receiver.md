# Flagship: g3 repetition-diversity receiver (less wire than f16, robust to bursts/AWGN)

Date: 2026-12-31. Script: `benchmarks/g3_diversity_receiver.py`. Raw rows:
`benchmarks/g3_diversity_receiver_results.jsonl`.

## Idea and API

`g3` packs each coordinate into 3 bits (`0.375 B/coord`, 8-level Lloyd-Max
Gaussian indices). Instead of spending 16 bits/coordinate on one `f16`
transmission, send the **same g3-quantized capsule over r independent channel
uses**, apply per-copy MAD winsorization, combine copies coordinate-wise, and
decode with the joint residual decoder:

```python
from holoneuralese import (
    encode_ntp_bytes, decode_ntp_bytes,
    combine_diverse_capsules, decode_capsule_diverse,
)

# Sender: one g3 frame, transmitted r times (or across r diversity branches).
frame = encode_ntp_bytes(capsule, bits="g3")

# Receiver: each branch decodes its frame (same payload) and sees an
# independent channel realization; combine then decode.
combined = combine_diverse_capsules(
    received_copies, method="mean",       # or "median"
    winsorize_each_sigma=4.0,
)
result = decode_capsule_diverse(
    received_copies, names, codebook, roles,
    method="mean", winsorize_each_sigma=4.0, refine_passes=8,
)
```

- `combine_diverse_capsules(capsules, method="mean"|"median",
  winsorize_each_sigma=None)` validates matching dim/namespace/roles and
  combines coordinate-wise without mutating inputs. Median rejects sparse
  outliers when fewer than half the copies are corrupted at a coordinate.
- `decode_capsule_diverse(...)` is the receiver convenience wrapper: combine
  then `decode_all_residual` (or the checked/energy-fallback path when
  `min_cosine`/`energy_fallback_margin` is supplied).
- MCP `holo_decode_all` exposes the same path with `ntp_uris` (1-64 URIs,
  mutually exclusive with single `ntp_uri`), `diversity_method` (`mean` or
  `median`), and `winsorize_each_sigma` (default 4.0). It validates matching
  metadata, combines, then decodes; responses include `diversity_copies`,
  `diversity_method`, and `winsorize_each_sigma`. Using `winsorize_sigma` with
  `ntp_uris` is rejected (use `winsorize_each_sigma`).
- `wire_bytes` below is `r * len(raw_frame)`; every repeated frame carries its
  full metadata (no hidden header compression). Latency/channel-use count is
  `r` times one transmit. Diversity assumes independent channel realizations
  per copy; correlated errors negate the gain.
- Wire-layer compression (`encode_ntp_bytes(..., compress=True)` /
  `encode_diversity_frames(..., compress=True)` / `decode_diversity_frames`)
  is lossless and independently decodable per frame. With zlib frames g3×2 is
  0.53–0.68× one f16 zlib frame and g3×3 is 0.79–1.02× (K=16/48/112); see
  [`g3 diversity wire`](g3_diversity_wire.md). Accuracy results below are
  unchanged because compression is lossless.

## Protocol

- Synthetic owner-run study: `d=1024`, `M=128` unit-unitary codebook
  (`seed=20300102`), equal unit branch weights, `K in {16, 48}`, 20 trials/cell.
- Source capsules are serialized/decoded through raw `f16` or `g3` NTP1
  frames **before** the channel is applied (quantization is part of the
  transmitted vector). Each copy then undergoes an independent channel draw.
- Channels: clean, AWGN 0/-6/-10 dB, cosmic impulse (1-4 coordinates at
  30× RMS), 16-sample burst, 64-sample burst (12× RMS), 20% block fade (0.1×).
- Every receiver applies 4-sigma MAD winsorization per copy (one copy for
  single formats), then `refine_passes=8` joint decoding.
- Reported per-cell means over 20 trials; paired bootstrap 95% CIs use 5,000
  resamples of paired trial differences (raw per-trial values in JSONL).

## Results

Raw frame sizes: `K=16`: f16 **2343 B**, g3 **703 B**, x2 **1406 B**, x3
**2109 B**; `K=48`: f16 **2855 B**, g3 **1215 B**, x2 **2430 B**, x3
**3645 B**. Thus `g3 x2` is smaller than one f16 frame at both loads
(0.60× / 0.85× bytes, 6 vs 16 bits/coord), and `g3 x3` is also smaller at
K=16 (0.90×, 9 bits/coord) but 1.28× at K=48.

### K=48 (20 trials/cell; Top-1 mean)

| scenario | f16 ×1 | g3 ×1 | g3 ×2 mean | g3 ×3 mean | g3 ×3 median |
|---|---:|---:|---:|---:|---:|
| clean | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| AWGN 0 dB | 0.9135 | 0.8292 | **0.9990** | **1.0000** | **1.0000** |
| AWGN -6 dB | 0.2260 | 0.1812 | **0.4115** | **0.6531** | 0.4510 |
| AWGN -10 dB | 0.0604 | 0.0656 | **0.1406** | **0.2302** | 0.1656 |
| cosmic impulse | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 16-sample burst | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 64-sample burst | 0.6594 | 0.8313 | **0.9823** | **0.9979** | **1.0000** |
| 20% block fade | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

Paired `g3 ×2 mean − f16 ×1` gains: AWGN 0 dB **+8.5 pp** [95% CI +6.1,
+10.9], AWGN -6 dB **+18.5 pp** [+14.4, +22.5], AWGN -10 dB **+8.0 pp**
[+5.5, +10.5], 64-sample burst **+32.3 pp** [+26.5, +37.9]; clean/impulse/
16-burst/fade are saturated at 1.0 for both. `g3 ×3 median` gains on the same
cells: +8.6, +22.5, +10.5, +34.1 pp respectively.

### K=16 (20 trials/cell; Top-1 mean)

| scenario | f16 ×1 | g3 ×1 | g3 ×2 mean | g3 ×3 mean | g3 ×3 median |
|---|---:|---:|---:|---:|---:|
| clean | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| AWGN 0 dB | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| AWGN -6 dB | 0.8406 | 0.7844 | **0.9938** | **0.9969** | **0.9969** |
| AWGN -10 dB | 0.3375 | 0.3281 | **0.7094** | **0.8812** | 0.7375 |
| cosmic impulse | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 16-sample burst | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 64-sample burst | 1.0000 | 0.9969 | 1.0000 | 1.0000 | 1.0000 |
| 20% block fade | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

At K=16, `g3 ×2 mean` uses 40% fewer wire bytes than f16 and raises AWGN -6 dB
by ~15.3 pp and AWGN -10 dB by ~37.2 pp; `g3 ×3 median` uses 10% fewer bytes
than f16 and reaches 0.9969 / 0.7375 at -6 / -10 dB.

## Interpretation

- This is a **joint source–channel diversity** result: 3-bit quantization saves
  enough bits per coordinate to buy two (or three) redundant transmissions
  inside the bandwidth of one f16 frame (for x2 at both loads; x3 at K=16).
  Per-copy winsorization removes sparse bursts/impulses; averaging reduces
  AWGN variance; median rejects burst-corrupted coordinates when at least two
  of three copies are clean.
- The win is not free: x2/x3 use 2/3 channel uses (latency/energy/slot cost),
  require independent channel realizations, and near high load the 3-bit
  quantization distortion still matters for a single copy. x3 at K=48 spends
  more bytes than f16 (1.28×), so x2 is the bandwidth-first operating point
  and x3 is a robustness-first option.
- Sparse impulse, 16-sample burst and 20% fade are already saturated after
  per-copy 4-sigma winsorization at these loads, so diversity adds no visible
  accuracy there; the measured gains are concentrated in AWGN and 64-sample
  burst cells.

## Operating envelope and failure modes

A follow-up stress test (`benchmarks/g3_diversity_envelope.py`,
`g3_diversity_envelope_results.jsonl`) maps burst length/amplitude, correlated
AWGN, and overlapping bursts at K=48 (15 trials/cell). Highlights: x3 median
reaches 0.8361/0.6611 Top-1 at 128/256-sample bursts vs f16 0.2056/0.0486;
but at copy-noise correlation rho=0.9/1.0, x2 mean falls to 0.8458/0.8639 vs
f16 0.8958/0.8889 (−5.0/−2.5 pp), and identical coherent bursts make x2/x3
equal g3×1 (0.7056). Details:
[`g3 diversity envelope`](g3_diversity_envelope.md).

## Caveats

Owner-run synthetic study on one Android/Termux VM, 20 trials/cell, one
dimension/codebook/seed, unit weights, ideal independent additive channel
draws; not independent replication, not RF/spacecraft data, and hardware
channel traces were not tested. No standard FEC/interleaver comparison under a
matched latency/LDPC budget was run; these are repetition diversity + robust
coordinate combining, not a coded-modulation theorem. Wire bytes count repeated
full NTP1 frames (metadata repeated); shared-header compression could reduce
bytes further but is not implemented/claimed here. Median rejection requires
fewer than half copies corrupted at a coordinate; fades/noise are independent
per copy in this simulation. CRC32 remains accidental-corruption detection,
not authentication; AEAD must wrap transport when confidentiality/authenticity
is needed.

## Reproduction

```sh
PYTHONPATH=src python benchmarks/g3_diversity_receiver.py
```
