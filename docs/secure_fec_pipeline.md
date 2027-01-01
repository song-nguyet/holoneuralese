# Secure FEC pipeline: AES-GCM envelope + Reed-Solomon erasure shards

Date: 2027-01-01. Script: `benchmarks/secure_fec_pipeline.py`. Raw rows:
`benchmarks/secure_fec_pipeline_results.jsonl`.

## Question

`docs/ntp_erasure_fec.md` protects frames against whole-packet erasures but its
CRC32 is only accidental-corruption detection. How do we compose it with the
authenticated encryption in `AEADTransport`, what does the authenticated
envelope cost in wire bytes, and where does AEAD verification occur relative
to NTP decoding?

## API (`src/holoneuralese/secure_fec.py`)

- `encode_secure_fec_shards(capsule, transport, data_shards=8,
  parity_shards=4, *, bits=None, compress=True, shard_size=None,
  associated_data=b"", nonce=None) -> FecShardSet`
  encodes an NTP1 frame, seals it with `AEADTransport.seal_bytes` (AES-256-GCM
  envelope `ntp1-aead://v1...`), and runs systematic RS(k,m) over the envelope
  UTF-8 bytes.
- `decode_secure_fec_shards(shard_set, transport, available, *,
  associated_data=b"") -> (capsule, metadata)` reconstructs from any `>= k`
  shards, decodes the envelope UTF-8, verifies/decrypts AEAD **before**
  `decode_ntp_bytes`, and returns the NTP capsule/metadata.
- `encode_secure_ntp_fec_packets(...)` / `decode_secure_ntp_fec_packets(...,
  ignore_corrupt=False)` use self-describing `NTF1` packets; grouped packets
  are available with `encode_secure_fec_shards(...).packetize_grouped(G)` and
  are auto-detected by `decode_secure_ntp_fec_packets`.
- **Sequenced replay-protected variants:** `encode_secure_fec_shards_sequenced`,
  `decode_secure_fec_shards_sequenced`, `encode_secure_ntp_fec_packets_sequenced`
  and `decode_secure_ntp_fec_packets_sequenced` use
  `AEADTransport.seal_sequenced`/`open_sequenced` with a caller-owned
  `ReplayWindow`; the sequence number is authenticated, a duplicate/out-of-window
  sequence raises `replayed or out-of-window`, and a failed key/context/sequence
  authentication does not consume replay-window state. The sequenced envelope
  adds 3 UTF-8 bytes for one-digit sequences in this benchmark (e.g. 787→790 B
  at K=16, 911→914 B at K=48, plus 3 shard/count-dependent packet framing).
- Validation: `transport` must be an `AEADTransport`, `shard_set` must be a
  `FecShardSet`, non-UTF-8 reconstructed payloads are rejected, and wrong
  keys/associated data/tampered ciphertext raise `ValueError`
  (`AEAD authentication failed`).

## Ordering and security properties

1. Per-packet `NTF1`/`NTG1` CRC32 and original-data CRC detect accidental
   packet corruption/mixing and support `ignore_corrupt=True` erasure
   handling; this is **not** authentication.
2. Any `>= k` valid shards reconstruct the envelope bytes; `k` is fixed by the
   config, so erasure tolerance is `m` shard losses.
3. AEAD verification/decryption happens before any NTP metadata/vector decode.
   A forged FEC message with valid FEC CRCs/data CRC but altered ciphertext
   fails AEAD (verified per row below). Wrong key or wrong associated data
   fails authentication.
4. Replay is not handled by the base `seal_bytes` helpers; use the sequenced
   variants above with a `ReplayWindow`, `SqliteReplayWindow` (persistent
   across restarts/local instances; see `docs/persistent_replay_window.md`),
   or supply caller sequence numbers / associated data. The in-memory replay
   window state is not durable; the SQLite window is local trusted state, not
   distributed consensus. Nonces must be unique per key; the benchmark uses
   distinct 12-byte counter nonces per message for one measurement key.

## CLI exposure (key-file based)

```sh
holoneuralese secure-fec-split --uri "ntp1://..." --key-file key.bin \
  --k 8 --m 8 --bits g3 --shards-per-packet 4 \
  --associated-data peer-A --sequence 7 --out-dir sec_packets
holoneuralese secure-fec-join --key-file key.bin \
  --associated-data peer-A --replay-db replay.sqlite \
  --packet sec_packets/shard_000.ntf1 ... --out recovered.uri
```

- Key files must contain exactly 32 raw bytes; keys are read from a path and
  never included in JSON output. CLI uses random AEAD nonces.
- `secure-fec-split` supports `--k/--m`, `--bits`, `--compress/--no-compress`,
  `--shard-size`, `--shards-per-packet` (NTF1 vs grouped NTG1),
  `--associated-data`, optional `--sequence` (authenticated sequence mode),
  and writes `shard_XXX.ntf1` / `group_XXX.ntg1` files.
- `secure-fec-join` auto-detects sequenced `v1s` envelopes: sequenced packets
  require `--replay-db` (SQLite `SqliteReplayWindow`), reject replay across CLI
  invocations, and reject `--replay-db` on non-sequenced packets. Wrong key,
  wrong associated data, tampered ciphertext, and undecodable NTP payloads fail
  closed; an undecodable authenticated payload does not consume its sequence.
  `--ignore-corrupt` skips CRC-failed packets/groups before AEAD verification.

## Binary envelope option and wire-size results

`binary_envelope=True` (CLI `--binary-envelope`) seals with the compact binary
AEAD envelope (`NTAB`/`NTAS`, 17/25 B header) instead of the Base64URL URI
envelope; decoders auto-detect. In
`benchmarks/secure_fec_binary_envelope.py` ->
`secure_fec_binary_envelope_results.jsonl` (d=1024/M=128, K=16/48,
rs_8_4/rs_8_8/rs_16_8, G=4), binary envelopes are **73.3–73.6%** of URI
envelopes (K=48 911→670 B; K=16 787→577 B), secure NTF1 packets are 19–23%
smaller, and grouped binary secure bytes are **0.56–0.76×** rep3. All 20/20
individual/grouped erasure patterns and valid-FEC forged-ciphertext
rejections passed. Full table/API: [`binary AEAD envelope`](binary_aead_envelope.md).

## Protocol

`d=1024`, `M=128`, compressed g3 frames (`552/637 B` at K=16/48), roles
`space-role-j`, `K in {16, 48}`, configs `rs_8_4`, `rs_8_8`, `rs_16_8`,
AES-256-GCM key `bytes(range(32))`, associated data `b"session-A"`. Plain
baseline uses the same config without AEAD. For each cell: 20 random individual
erasure patterns at full tolerance `m` packets, 20 random grouped erasure
patterns at `m/4` groups (G=4), plus forged-ciphertext rejection with valid FEC
framing; all decoded against expected capsule/metadata.

## Results

| K | config | frame B | AEAD envelope B | plain NTF1 B | secure NTF1 B | secure/plain | secure grouped B | grouped vs rep×3 | individual / grouped erasures | tamper rejected |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 16 | rs_8_4 | 544 | 787 | 1044 | 1416 | 1.356× | 1248 | 0.765× | 20/20 / 20/20 | yes |
| 16 | rs_8_8 | 544 | 787 | 1392 | 1888 | 1.356× | 1664 | 1.020× | 20/20 / 20/20 | yes |
| 16 | rs_16_8 | 544 | 787 | 1272 | 1656 | 1.302× | 1320 | 0.809× | 20/20 / 20/20 | yes |
| 48 | rs_8_4 | 637 | 911 | 1188 | 1596 | 1.343× | 1428 | 0.747× | 20/20 / 20/20 | yes |
| 48 | rs_8_8 | 637 | 911 | 1584 | 2128 | 1.343× | 1904 | 0.996× | 20/20 / 20/20 | yes |
| 48 | rs_16_8 | 637 | 911 | 1416 | 1824 | 1.288× | 1488 | 0.779× | 20/20 / 20/20 | yes |

- AES-GCM envelope expansion is ~1.43–1.45× the raw compressed g3 frame
  (12 B nonce + 16 B tag + `ntp1-aead://v1.` prefix + Base64URL ~4/3); secure
  individual packets are 1.29–1.36× plain FEC packets. Grouped secure packets
  at G=4 remain 0.75–0.81× three-copy repetition for `rs_8_4`/`rs_16_8`
  (`rs_8_8` is ~1.0×).
- All 20/20 individual and grouped erasure patterns recovered exact
  capsule/metadata; every forged-ciphertext message (valid FEC framing, wrong
  AEAD tag) was rejected with `authentication failed`. Sequenced envelopes add
  3 bytes for one-digit sequences (787→790 B at K=16; 911→914 B at K=48) and
  also pass roundtrip/replay/tamper tests in `tests/test_secure_fec.py`.

## Caveats

Owner-run synthetic study on one host, one dimension/codebook/seed, two loads,
three configs, 20 erasure patterns/cell; not independent replication, not RF
data. Envelope expansion and packet bytes are specific to the Base64URL AEAD
URI format and compressed g3 frames; larger frames/other quantizers change
ratios. Security relies on `cryptography`'s AES-GCM implementation
(`pip install 'holoneuralese[aead]'`), unique nonces per key, and correct
associated-data/replay policy; the helpers do not provide key exchange,
forward secrecy, durable replay state, or protection against traffic analysis
(lengths/timing remain visible). Per-shard CRC32 is only accidental-corruption
detection; grouped packets lose all G shards on loss/corruption.

## Reproduction

```sh
PYTHONPATH=src python benchmarks/secure_fec_pipeline.py
```
