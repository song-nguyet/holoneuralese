# Gaussian 3-bit Lloyd-Max `g3` wire precision

Date: 2026-12-30. Script: `benchmarks/gauss3_quantization.py`. Raw rows:
`benchmarks/gauss3_quantization_results.jsonl`.

## Question

`g4` stores 16-level Lloyd-Max Gaussian indices at 0.5 byte/coordinate.
Can an 8-level 3-bit Gaussian code (`g3`, packed 8 indices into 3 bytes) cut
the vector payload by another 25% while remaining usable at moderate load,
and how does its accuracy/size tradeoff compare with `i4`, `g4`, `i8` and
`f16`?

## Format

- `meta["q"] = "g3"`, `meta["sc"] = std(psi)`.
- Fixed 8-level Lloyd-Max centroids for a standard normal (unscaled levels):
  `[-2.151946, -1.343909, -0.756005, -0.245094, 0.245094, 0.756005,
  1.343909, 2.151946]`; reconstruction is `level[idx] * sc`.
- Unsigned 3-bit indices packed little-endian; each group of 8 symbols uses
  3 bytes, and the final group is truncated to `ceil(3*d/8)` bytes with zero
  padding bits (the decoder ignores trailing padding bits, like the nibble
  packer).
- Vector payload is `ceil(3*d/8)` bytes: 384 B at `d=1024` versus 512 B for
  `i4`/`g4` (128 B less). `encode_ntp_uri/-bytes`, `decode_ntp_uri/-bytes`,
  CLI `--bits g3`, and MCP `holo_compose_capsule` `bits="g3"` support it;
  older frames with `q="i4"/"g4"` keep their decoders.

## Protocol

- Synthetic unit-unitary codebook, `d=1024`, `M=256`, roles `r0..r(K-1)`,
  weights `U(0.5,1)`, distinct codebook entries; paired trials reuse the same
  capsule across formats.
- `K=112` (heuristic ratio `K log2(M)/d = 0.875`, 4 trials) and `K=128`
  (ratio `1.0`, 6 trials).
- For each format: encode/decode round-trip size (raw binary frame,
  zlib-compressed frame, `ntp1://` URI chars), whole-vector cosine and MSE,
  and per-capsule branch Top-1 under greedy joint decode and `refine_passes=8`.
- Seed `20270207`; 4/6 trials per cell. Owner-run synthetic results, not
  independent replication.

## Results

### K=112 (ratio 0.875, 4 paired trials)

| format | binary B | zlib B | URI chars | cosine | MSE | greedy Top-1 | refine8 Top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| f16 | 2767.0 | 2268.2 | 3031.8 | 1.00000 | ~0 | 0.8728 | 1.0000 |
| i8 | 1768.0 | 1341.0 | 1795.2 | 0.99997 | 4.0e-6 | 0.8638 | 1.0000 |
| i4 | 1254.5 | 774.5 | 1039.8 | 0.98982 | 1.291e-3 | 0.8705 | 1.0000 |
| g4 | 1254.5 | 869.5 | 1166.8 | 0.99516 | 6.052e-4 | **0.8973** | 1.0000 |
| g3 | **1126.5** | **743.8** | **999.0** | 0.98277 | 2.136e-3 | 0.6830 | **1.0000** |

### K=128 (ratio 1.0, 6 paired trials)

| format | binary B | zlib B | URI chars | cosine | MSE | greedy Top-1 | refine8 Top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| f16 | 2879.0 | 2306.7 | 3083.0 | 1.00000 | ~0 | 0.5404 | **0.9102** |
| i8 | 1879.8 | 1384.3 | 1853.2 | 0.99997 | 4.2e-6 | 0.5404 | 0.8984 |
| i4 | 1366.8 | 822.2 | 1103.7 | 0.99028 | 1.432e-3 | 0.4414 | 0.6263 |
| g4 | 1366.3 | 912.8 | 1224.5 | 0.99531 | 6.746e-4 | 0.4805 | 0.7435 |
| g3 | **1238.3** | **783.5** | **1051.8** | 0.98294 | 2.445e-3 | 0.4505 | 0.7044 |

At `K=128` per-trial refine8 values were highly variable (e.g. g3
`[0.3672, 0.4688, 1.0, 1.0, 1.0, 0.3906]`; see JSONL for all formats).

## Interpretation

- `g3` is the smallest wire format here: 128 B less raw binary than `g4`/`i4`
  at `d=1024` (the vector payload drops 512 -> 384 B), 10-11% smaller complete
  binary frames, and 4-14% smaller URI text than `i4`/`g4` in these cells.
  zlib compresses `g3` less (3-bit patterns are less byte-aligned), but the
  compressed frame is still slightly smaller than `i4` and `g4`.
- The cost is distortion: at `K=112`, `g3` MSE is ~1.65x `i4` and ~3.5x `g4`,
  and greedy joint Top-1 falls sharply (0.683 vs 0.871/0.897). Refine8
  recovers to 1.000 at ratio 0.875, so `g3` is only appropriate when the
  decoder can spend refinement passes and the byte saving matters.
- Near ratio 1.0 `g3` refine8 (0.704) sits between `i4` (0.626) and `g4`
  (0.744) in this small sample, with large per-trial variance; it does not
  remove the boundary degradation versus `f16` (0.910).
- Independent-codebook follow-up (`benchmarks/g3_independent_codebooks.py`,
  12 codebooks, 2 capsules/cell): K=112 refine8 is 1.0000 for all formats
  while greedy g3 trails g4 by 5.25 pp [−11.31, −0.19]; K=128 refine8 g3
  0.7751 vs g4 0.8604 (paired −8.53 pp [−16.24, −0.23]) and i4 0.8158
  (−4.07 pp, CI includes 0). See
  [`g3 independent codebooks`](g3_independent_codebooks.md).
- Repetition-diversity receiver follows the same low-bit tradeoff: two g3
  frames can use fewer wire bytes than one f16 frame and, with per-copy
  winsorization and coordinate mean/median, substantially outperform f16 on
  AWGN and 64-sample bursts. See
  [`g3 diversity receiver`](g3_diversity_receiver.md).

## Caveats

Owner-run synthetic float64 capsules on one Android/Termux VM, 4/6 paired
trials per cell, one dimension/codebook/seed family, unit-unitary codebook,
no channel noise, and no learned embeddings. The 3-bit Lloyd-Max constants are
standard Gaussian fixed-point levels, not trained on the tested capsules. The
packer pads the last symbol group with zero bits and the decoder ignores
trailing padding bits; CRC32 detects accidental corruption only, not
authentication. Results are not independent replication and the retrieval
comparison has wide variance near the counting boundary.

## Reproduction

```sh
PYTHONPATH=src python benchmarks/gauss3_quantization.py
```
