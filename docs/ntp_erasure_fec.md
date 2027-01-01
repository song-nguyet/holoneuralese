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
- `FecShardSet.packetize()` returns self-describing shard packets:
  magic `NTF1` (4 B), k (1 B), m (1 B), index (1 B), original length
  (uint32 LE), original-data CRC32 (uint32 LE), shard payload, packet CRC32
  (4 B) = **19 B overhead/shard**.
  `decode_fec_packets(packets)` / `decode_ntp_fec_packets(packets)` validate
  per-packet magic/length/CRC/index and consistent k,m,length,shard-size,
  original-data-CRC metadata across packets, reject duplicates/malformed/
  mixed-message packets, reconstruct from any `>= k` packets, and verify the
  reconstructed data CRC32. `encode_ntp_fec_packets(...)` produces the framed
  packets directly. Passing `ignore_corrupt=True` to
  `decode_fec_packets`/`decode_ntp_fec_packets` treats packets that fail
  per-packet parsing/CRC/magic/header validation as erased and skipped (the
  receiver discards a CRC-failed packet); consistent metadata, duplicate
  indices, and the reconstructed-data CRC are still enforced, and at least
  `k` valid packets are required. This is accidental-corruption handling, not
  authentication against forged CRCs.

**Caveat:** payload bytes below omit the 19 B per-packet header/CRC; framed
packet bytes are reported in the packet-framing section. The NTP frame's
CRC32 catches accidental corruption, not adversarial tampering; use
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

## Self-describing packet framing overhead

`benchmarks/ntp_fec_packets.py` ->
`ntp_fec_packets_results.jsonl` measures actual framed `NTF1` packets
(19 B header+CRC per shard, including data CRC) and verifies NTP round-trips
for 20/20 random erasure patterns per config, plus 20/20 mixed patterns that
replace 2 of the `m` losses with CRC-detectable corrupted packets skipped via
`ignore_corrupt=True` (2 erasures + 2 corrupt for rs_8_4, 6+2 for rs_8_8 and
rs_16_8, 14+2 for rs_16_16). At K=48 (compressed g3 frame
637 B):

| config | shards | shard B | payload B | framed bytes | framing overhead | framed vs rep2 (1274 B) | framed vs rep3 (1911 B) | p=.20 | p=.30 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rs_8_4 | 12 | 80 | 960 | 1188 | 228 | 0.93× | 0.62× | .9274 | .7237 |
| rs_8_8 | 16 | 80 | 1280 | 1584 | 304 | 1.24× | 0.83× | .9985 | .9743 |
| rs_16_8 | 24 | 40 | 960 | 1416 | 456 | 1.11× | 0.74× | .9638 | .7250 |
| rs_16_16 | 32 | 40 | 1280 | 1888 | 608 | 1.48× | 0.99× | .99997 | .9948 |

At K=16 (frame 544 B): rs_8_8 framed 1392 B vs rep3 1632 B (0.85×),
rs_16_16 framed 1696 B vs rep3 1632 B (1.04×). Framing adds 24–56% over
payload depending on shard count/size; rs_8_8/rs_16_16 still fit below
three-frame repetition at K=48, and rs_8_4 fits below rep2 at both loads
(1044/1188 B). All 20/20 erasure-pattern NTP roundtrips passed per config, as
did 20/20 mixed erasure+corruption patterns with `ignore_corrupt=True`
(corrupted packets discarded as erasures, within the same `m` loss budget);
malformed/tampered/duplicate/inconsistent/mixed-message packets and
recomputed-packet-CRC shard corruption still raise `ValueError`.

## Grouped `NTG1` packets

`FecShardSet.packetize_grouped(shards_per_packet=G)` returns `NTG1` packets
carrying G contiguous shards with a 20 B header/CRC per packet (amortized
20/G B/shard vs 19 B/shard for `NTF1`); `decode_fec_packets` accepts both
formats, and `ignore_corrupt=True` drops all shards of a CRC-failed group.
At K=48, `rs_8_8`/`rs_16_16` with G=4 take 1360/1440 B (0.71–0.75× rep3)
versus 1584/1888 B for `NTF1`, with 20/20 full-tolerance packet-erasure
roundtrips per cell; packet-level loss tolerance is `floor(m/G)` and p=.20
success for `rs_8_8` G=4 is 0.9728 vs 0.9985 for 16 individual packets.
Full tables and burst-model caveats: [`grouped FEC packets`](ntp_fec_grouped.md);
raw rows `benchmarks/ntp_fec_grouped_results.jsonl`.

## Authenticated transport composition

`secure_fec.py` composes `AEADTransport` AES-256-GCM with this FEC codec:
frames are sealed first, the envelope bytes are sharded, and the reconstructed
envelope is authenticated/decrypted before NTP decoding. See
[`secure FEC pipeline`](secure_fec_pipeline.md) and
`benchmarks/secure_fec_pipeline_results.jsonl` for wire overhead (envelope
~1.43–1.45× raw frame; secure packets 1.29–1.36× plain FEC) and tamper
rejection tests. Per-shard CRC32 remains accidental-corruption detection only.

## CLI and MCP exposure

The packet codec is available without writing Python:

```sh
holoneuralese fec-split --uri "ntp1://..." --k 8 --m 8 --bits g3 \
  --out-dir fec_packets
holoneuralese fec-join --packet fec_packets/shard_000.ntf1 \
  --packet fec_packets/shard_001.ntf1 ... --ignore-corrupt \
  --out recovered.ntp --out-format binary-zlib
```

- `fec-split` decodes the input capsule, re-serializes it with `--bits`
  (f16 if omitted) and zlib compression (default `--compress`, disable with
  `--no-compress`), and writes self-describing `shard_XXX.ntf1` packets plus
  JSON metadata (dim, roles, quantization, shard size, packet count/bytes).
  `--shards-per-packet G` (G>1) emits grouped `NTG1` packets
  (`group_XXX.ntg1`) amortizing the 20 B header across G contiguous shards;
  `fec-join` auto-detects both formats.
- `fec-inspect` reads repeated `--packet` files and reports metadata
  (k/m, original length, shard size, data CRC, format NTF1/NTG1/mixed),
  available/missing shard indices, corrupt packet count with
  `--ignore-corrupt`, and whether at least `k` shards are present
  (`recoverable`); it validates packet framing/CRC/metadata/duplicates like
  decode but does not reconstruct the payload or verify reconstructed-data
  CRC. MCP `holo_fec_inspect` exposes the same inspection on base64 packets.
- `fec-plan --frame-bytes N ...` or `fec-plan --uri .../--file ...
  [--bits 4|8|g4|g3] [--[no-]compress]` compares NTF1/NTG1 group sizes by
  exact framed bytes, packet count/tolerance, independent binomial success and
  exact two-state burst-loss success via `plan_fec_options` /
  `plan_capsule_fec_options`. For capsule input the frame bytes are derived by
  serializing the capsule with the chosen quantization/compression; either
  `--frame-bytes` or `--uri/--file` must be provided, not both. It returns
  candidates; when constraints are supplied, each option reports
  `fits_max_packet_bytes` / `meets_min_burst_success` and
  `recommended_group_size` picks the eligible option with smallest total bytes
  (ties: higher burst success, smaller group); no recommendation without
  constraints. Group sizes not dividing both k and m are skipped. MCP
  `holo_fec_plan` exposes the same planner (with either `frame_bytes` or
  `ntp_uri` + `bits`/`compress`).
- `fec-join` reads one packet per repeated `--packet` path, reconstructs from
  any `>= k` valid shards, and writes URI/binary/binary-zlib output without
  re-quantizing (`normalize_ntp_bytes` / `ntp_bytes_to_uri` preserve the exact
  packed quantized frame bytes). `--ignore-corrupt` behaves like the library
  flag (for a grouped packet it drops all shards in that group); the default
  is strict failure on any CRC-failed packet.
- MCP `holo_fec_split` accepts `ntp_uri`, `data_shards`, `parity_shards`,
  optional `bits`, `compress`, `shard_size`, `shards_per_packet` (1 = NTF1,
  >1 = grouped NTG1), and returns standard base64 packets plus metadata
  (`packet_format`, `shards_per_packet`). MCP `holo_fec_join` accepts
  `packets` (base64 strings) and optional `ignore_corrupt`, returning an
  `ntp_uri` reconstructed without re-quantization. Both tools report CRC-only
  scope: they are accidental-corruption/erasure handling, not sender
  authentication or confidentiality (use AEAD for those).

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

## Performance notes

GF(256) arithmetic is pure Python/NumPy. Decode uses an inner-dimension
broadcast matmul (2.0–5.8× faster than the legacy row loop at 16/32/64-square
shapes), a systematic fast path when all `k` data shards are present, and a
bounded `lru_cache(128)` of read-only selected-inverse matrices; see
`docs/fec_speed.md` and `benchmarks/fec_speed_results.jsonl` for measured
timings and caveats.

## Reproduction

```sh
PYTHONPATH=src python benchmarks/ntp_erasure_fec.py
PYTHONPATH=src python benchmarks/fec_speed.py
```
