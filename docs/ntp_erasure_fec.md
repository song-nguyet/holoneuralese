# Reed-Solomon erasure FEC for NTP1 frames

Date: 2027-01-01. Script: `benchmarks/ntp_erasure_fec.py`. Raw rows:
`benchmarks/ntp_erasure_fec_results.jsonl`.

## Question

The g3 diversity receiver protects a capsule against *additive vector noise*
and bursts, but if a whole transmitted packet is erased, repetition and
decoding cannot recover it. Can a systematic Reed-Solomon erasure code over
GF(256) protect compressed NTP1 frames at lower packet overhead than sending
repeated full frames?

## API

`holoneuralese.fec` (exported at package top level):

- `encode_fec_shards(data, data_shards=8, parity_shards=4,
  shard_size=None) -> FecShardSet`: splits bytes into `k` systematic data
  shards and `m` GF(256) parity shards (primitive polynomial `0x11D`;
  Vandermonde generator normalized so data shards are unchanged). Shard size
  defaults to `ceil(len(data)/k)`; bytes are zero-padded before parity and
  trimmed to `original_length` on decode. Requires `k,m >= 1`,
  `k + m <= 255`.
- `FecShardSet.decode(available)`: reconstructs original bytes from any
  `>= k` shards. `available` is a sequence of exactly `k + m` entries with
  `bytes`/`None` or a `{shard_index: bytes}` mapping; fewer than `k` raises
  `ValueError`. Inputs with wrong shard length/index are rejected.
- `encode_ntp_fec_shards(capsule, k, m, bits=..., compress=..., shard_size=...)`
  and `decode_ntp_fec_shards(shard_set, available)` wrap raw NTP1 frame
  serialization and still run the NTP1 CRC32 check after reconstruction. A
  corrupted shard treated as data fails CRC32; CRC32 is not authentication.

**Caveat:** payload bytes below do not include per-shard packet headers/index
fields or a separate manifest; a network protocol must frame those. The NTP
frame's CRC32 catches accidental corruption, not adversarial tampering; use
AEADTransport where authentication/confidentiality is required.

## Protocol

- Representative capsules: `d=1024`, `M=128` unit-unitary codebook
  (`seed=20300102`), `K in {16, 48}`, serialized as zlib-compressed g3 NTP1
  frames (544 B / 637 B in this run).
- Independent packet-erasure model with erasure probability
  `p in {0.05, 0.10, 0.20, 0.30, 0.40}`.
- Baselines: one frame (`success = 1-p`), two or three repeated full frames
  (`success = 1 - p^r`, any copy surviving; `wire = r * frame_bytes`, slots `r`).
- RS configs `(k,m) in {(8,4),(8,8),(16,8),(16,16)}` with
  `shard_size = ceil(frame_bytes/k)`, payload bytes `(k+m)*shard_size`,
  transmission slots `k+m`, erasure tolerance `m`, success
  `P(Bin(k+m, p) >= k)` (exact binomial).
- Each RS config verified on real `encode_ntp_fec_shards` /
  `decode_ntp_fec_shards` round-trips for 20 random patterns erasing exactly
  `m` shards; all 20/20 matched the expected capsule in every config.
- Owner-run synthetic size/probability accounting; encode/decode timings
  measured once per config on one Android/Termux VM (device-dependent).

## Results

### K=48, compressed g3 frame 637 B

Baselines: single 637 B/slot1 success `1-p`; repetition×2 1274 B/slots2
success `1-p²`; repetition×3 1911 B/slots3 success `1-p³`.

| config | shards (k+m) | shard B | wire B | slots | tolerance | p=.10 | p=.20 | p=.30 | p=.40 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| repetition×2 | — | — | 1274 | 2 | 1 pkt | 0.9900 | 0.9600 | 0.9100 | 0.8400 |
| repetition×3 | — | — | 1911 | 3 | 2 pkt | 0.9990 | 0.9920 | 0.9730 | 0.9360 |
| rs_8_4 | 8+4 | 80 | 960 | 12 | 4 | 0.9957 | 0.9274 | 0.7237 | 0.4382 |
| rs_8_8 | 8+8 | 80 | 1280 | 16 | 8 | **0.99999** | **0.9985** | **0.9743** | 0.8577 |
| rs_16_8 | 16+8 | 40 | 960 | 24 | 8 | 0.9997 | 0.9638 | 0.7250 | 0.3279 |
| rs_16_16 | 16+16 | 40 | **1280** | 32 | 16 | **1.0000** | **0.99997** | **0.9948** | **0.9080** |

### K=16, compressed g3 frame 544 B

Baselines: single 544 B/slot1; repetition×2 1088 B/slots2; repetition×3
1632 B/slots3. RS configs have `shard_size` 68 B for k=8 and 34 B for k=16:

| config | wire B | slots | tolerance | p=.10 | p=.20 | p=.30 | p=.40 |
|---|---:|---:|---:|---:|---:|---:|---:|
| repetition×2 | 1088 | 2 | 1 pkt | 0.9900 | 0.9600 | 0.9100 | 0.8400 |
| repetition×3 | 1632 | 3 | 2 pkt | 0.9990 | 0.9920 | 0.9730 | 0.9360 |
| rs_8_4 | 816 | 12 | 4 | 0.9957 | 0.9274 | 0.7237 | 0.4382 |
| rs_8_8 | 1088 | 16 | 8 | **0.99999** | **0.9985** | **0.9743** | 0.8577 |
| rs_16_8 | 816 | 24 | 8 | 0.9997 | 0.9638 | 0.7250 | 0.3279 |
| rs_16_16 | 1088 | 32 | 16 | **1.0000** | **0.99997** | **0.9948** | **0.9080** |

At matched payload bytes (~1280 B at K=48 / ~1088 B at K=16), `rs_8_8` and
`rs_16_16` outperform repetition×2 (e.g., at p=.30, K=48: 0.9743/0.9948 vs
0.9100) and approach or beat repetition×3 at lower bytes (rs_8_8 1280 B vs
repetition×3 1911 B). `rs_16_16` has higher slot count and decoding cost but
tolerates 16 erasures at the same payload bytes. `rs_8_4` is smaller than
repetition×2 but only wins at low erasure rates; `rs_16_8` spends many slots
without improving the byte budget.

Round-trip verification: all RS configs recovered the exact capsule/NTP
metadata for 20/20 random erasure patterns per cell (erasing exactly `m`
shards). Encoded/decoded shard timing at K=48 was roughly 0.9–8 ms encode and
1.5–4.1 ms decode on this VM (see JSONL).

## Caveats

Owner-run synthetic packet-erasure model, independent uniform erasures,
payload bytes excluding shard headers/manifests, one dimension/codebook/seed,
two loads; not independent replication, not RF data, and no burst-correlated
packet-loss or packet-reordering model. GF(256) arithmetic is pure Python/
NumPy with a small k,m limit (`k+m<=255`); shard size must be chosen by the
caller for payloads larger than the tested frames. CRC32 is accidental-error
detection; authenticating/encrypting the shards remains the caller's
responsibility (e.g., AEADTransport per shard with replay policy). Latency
slots assume one shard per slot; parallel transmission can reduce wall time
but not bandwidth.

## Reproduction

```sh
PYTHONPATH=src python benchmarks/ntp_erasure_fec.py
```
