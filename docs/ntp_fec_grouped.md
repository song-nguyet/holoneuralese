# Grouped `NTG1` FEC packets: lower framing overhead, coarser loss

Date: 2027-01-01. Script: `benchmarks/ntp_fec_grouped.py`. Raw rows:
`benchmarks/ntp_fec_grouped_results.jsonl`.

## Question

Individual `NTF1` packets spend 19 B of header/CRC per shard; for small
shards (34–80 B on compressed g3 frames) that is a substantial fraction of
wire cost. `FecShardSet.packetize_grouped(shards_per_packet=G)` packs `G`
contiguous shards into one `NTG1` packet with a 20 B packet header/CRC, i.e.
amortized `20/G` bytes per shard. What is the byte saving and what is the
cost in packet-loss tolerance?

## Format and API

- `NTG1` layout: magic (4 B), k (1 B), m (1 B), start shard index (1 B),
  shard count (1 B), original length (uint32 LE), original-data CRC32
  (uint32 LE), `count` contiguous shards, packet CRC32 (4 B). Total framing
  is 20 B per packet.
- `decode_fec_packets` / `decode_ntp_fec_packets` accept `NTF1` and/or `NTG1`
  packets with the same strict validation (per-packet CRC, consistent
  k/m/original length/shard size/original-data CRC, duplicate shard index
  rejection, reconstructed-data CRC). `ignore_corrupt=True` discards a
  CRC-failed grouped packet and therefore all its shards.
- Losing one grouped packet erases `G` shards (or the last partial group),
  so tolerance is in whole packets: with `G` dividing `k` and `m`,
  `floor(m/G)` packet losses are correctable, and independent packet loss
  probability `p` has success `P(Binomial(n/G, p) <= m/G)`.

## Protocol

`d=1024`, `M=128`, compressed g3 frames, roles `space-role-j`,
`K in {16, 48}`, configs `rs_8_8` / `rs_16_16`, `G in {2, 4, 8}` (divisors of
k/m), `shard_size = ceil(frame_bytes / k)` as in the earlier packet study.
For each cell 20 random packet-erasure patterns at the full tolerance
`m/G` were decoded and verified against the expected capsule and metadata.

## Results

| K | config | G | packets | grouped B | NTF1 B | vs NTF1 | vs rep×3 | p=.20 packets | p=.30 packets | verify |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | rs_8_8 | 2 | 8 | 1248 | 1392 | 0.90× | 0.76× | 0.9896 | 0.9420 | 20/20 |
| 16 | rs_8_8 | 4 | 4 | 1168 | 1392 | 0.84× | 0.72× | 0.9728 | 0.9163 | 20/20 |
| 16 | rs_8_8 | 8 | 2 | 1128 | 1392 | 0.81× | 0.69× | 0.9600 | 0.9100 | 20/20 |
| 16 | rs_16_16 | 2 | 16 | 1408 | 1696 | 0.83× | 0.86× | 0.9985 | 0.9743 | 20/20 |
| 16 | rs_16_16 | 4 | 8 | 1248 | 1696 | 0.74× | 0.76× | 0.9896 | 0.9420 | 20/20 |
| 16 | rs_16_16 | 8 | 4 | 1168 | 1696 | 0.69× | 0.72× | 0.9728 | 0.9163 | 20/20 |
| 48 | rs_8_8 | 2 | 8 | 1440 | 1584 | 0.91× | 0.75× | 0.9896 | 0.9420 | 20/20 |
| 48 | rs_8_8 | 4 | 4 | 1360 | 1584 | 0.86× | 0.71× | 0.9728 | 0.9163 | 20/20 |
| 48 | rs_8_8 | 8 | 2 | 1320 | 1584 | 0.83× | 0.69× | 0.9600 | 0.9100 | 20/20 |
| 48 | rs_16_16 | 2 | 16 | 1600 | 1888 | 0.85× | 0.84× | 0.9985 | 0.9743 | 20/20 |
| 48 | rs_16_16 | 4 | 8 | 1440 | 1888 | 0.76× | 0.75× | 0.9896 | 0.9420 | 20/20 |
| 48 | rs_16_16 | 8 | 4 | 1360 | 1888 | 0.72× | 0.71× | 0.9728 | 0.9163 | 20/20 |

At K=48 `rs_8_8`/`rs_16_16` with G=4 use 1360/1440 B versus 1584/1888 B
for individual `NTF1` packets (14–24% fewer bytes; 0.71–0.75× one
three-copy repetition) while tolerating `m/G` lost grouped packets. G=8
saves another 40 B but collapses `rs_8_8` to 2 packets (only 1 packet may be
lost).

## Interpretation and caveats

- Grouping reduces framing overhead (e.g. K=48 `rs_16_16`: 608 B NTF1
  overhead → 160 B grouped at G=4) at the cost of coarser loss granularity.
  Under an independent per-packet loss model at p=.20, K=48 `rs_8_8` G=4
  succeeds 0.9728 versus 0.9985 for 16 individual packets with the same
  payload/tolerance (more packets give finer loss granularity). Choose G based
  on measured per-packet loss probability, MTU, and whether a lost packet is
  likely to erase a group of contiguous shards.
- The packet-loss model here is independent per **packet** and idealized;
  burst packet loss, MTU limits, and real network loss correlations are not
  tested here. A follow-up exact Gilbert-Elliott burst-loss analysis
  (`docs/ntp_fec_burst_loss.md`) shows grouping trades resilience for bytes:
  at K=48 `rs_16_16` p=.1/L=4, G=1 is 0.9889 (1888 B) vs G=8 0.9286
  (1360 B); independent-erasure success probabilities overstate bursty-link
  reliability. Owner-run synthetic studies (one d/M/seed, 20 erasure
  patterns/cell and exact Markov burst-loss DP), not independent replication
  or RF data.
- CRC32 catches accidental corruption/mixed shards, not authentication;
  use AEAD for integrity/confidentiality. The `NTG1` framing adds 20 B per
  packet (1 B more than `NTF1`) and at G=1 is less efficient than `NTF1`;
  use `packetize()` for individual shards.
- CLI/MCP: grouped packets are exposed via CLI
  `fec-split --shards-per-packet G` / MCP `holo_fec_split` with
  `shards_per_packet`, and `fec-join` / `holo_fec_join` accept `NTG1`
  automatically; `--ignore-corrupt` / `ignore_corrupt` discards CRC-failed
  groups.

## Reproduction

```sh
PYTHONPATH=src python benchmarks/ntp_fec_grouped.py
```
