# Compressed g3 diversity frames: wire-size accounting

Date: 2026-12-31. Script: `benchmarks/g3_diversity_wire.py`. Raw rows:
`benchmarks/g3_diversity_wire_results.jsonl`.

## Question

The flagship diversity study counted **uncompressed** raw NTP1 frames. The
NTP1 wire layer already supports lossless zlib frames (`encode_ntp_bytes(...,
compress=True)`, auto-detected by `decode_ntp_bytes`). How much further do
independently compressed g3 frames shrink repetition-diversity bytes, with no
shared-header assumption and no change to decoded vectors?

## API

`encode_diversity_frames(capsule, copies=3, *, bits="g3", compress=True)`
returns `copies` complete, independently decodable NTP1 frames (the same
frame object repeated; transmit each over a separate channel use).
`decode_diversity_frames(frames)` decodes a list/tuple of 1–64 raw or
zlib-compressed frames via `decode_ntp_bytes` and returns
`[(capsule, metadata), ...]`. Both validate copies/frame-list bounds and
reject malformed/tampered frames.

## Protocol

- `d=1024`, `M=128` unit-unitary codebook (`seed=20300102`), roles
  `space-role-j`, `K in {16, 48, 112}`, one representative capsule per K.
- Compare raw vs zlib frame bytes for `f16` and `g3`; multiply per-frame g3
  zlib size by 2/3 for x2/x3 diversity. Ratios use `f16` zlib (the fair
  compressed single-frame baseline) and raw `f16` (the older baseline).
- Verify compressed vs raw g3 frames decode to identical vectors and that
  `decode_diversity_frames` returns matching capsules.
- Owner-run synthetic measurement, not independent replication; sizes include
  full metadata per frame (no shared-header compression).

## Results

| K | f16 raw | f16 zlib | g3 raw | g3 zlib | g3×2 zlib total | g3×3 zlib total | x2 / f16-zlib | x3 / f16-zlib |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 2343 | 2066 | 703 | 544 | **1088** | **1632** | **0.53×** | **0.79×** |
| 48 | 2855 | 2151 | 1215 | 637 | **1274** | **1911** | **0.59×** | **0.89×** |
| 112 | 3891 | 2305 | 2250 | 781 | **1562** | **2343** | **0.68×** | **1.02×** |

Relative to **raw f16** frames, g3×2 zlib is 0.40–0.46× and g3×3 zlib is
0.60–0.70× across these K. g3 compresses much more than f16 in these frames
(g3 zlib/raw 0.35–0.77 vs f16 0.59–0.88), because low-bit indices and metadata
share repeated patterns; zlib is lossless and decoded vectors match exactly.
URI text (`ntp1://`, always zlib+Base64) is also much smaller per g3 copy:
733/857/1049 chars vs f16 2762/2875/3081 at K=16/48/112.

## Interpretation

- Use `encode_diversity_frames(cap, copies=2|3, bits="g3", compress=True)`
  for the bandwidth-first repetition-diversity path: compressed g3×2 is
  0.53–0.68× one compressed f16 frame, and g3×3 is also smaller than f16 at
  K=16/48 (0.79×/0.89×), reaching parity at K=112 (1.02×).
- The accuracy results and failure modes from `g3_diversity_receiver.md` and
  `g3_diversity_envelope.md` are unchanged because zlib is lossless; what
  changes is wire cost. The existing envelope/benchmark artifacts cite raw
  frame sizes; use the table above for compressed transport accounting.
- Compression does not change the diversity requirement: copies must still
  experience independent channel realizations (latency/channel uses scale
  with `copies`).

## Caveats

Owner-run synthetic size accounting on a few fixed capsules/codebooks, not
independent replication; zlib frame size depends on role names, metadata, and
payload entropy (longer/different names and larger M can change ratios).
Encoded frames repeat metadata in every packet (no shared-header compression);
CRC32 is accidental-corruption detection, not authentication. Real transport
must add AEAD/replay handling if required.

## Reproduction

```sh
PYTHONPATH=src python benchmarks/g3_diversity_wire.py
```
