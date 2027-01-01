# Binary AEAD envelopes for compact AEAD + FEC transport

Date: 2027-01-01. Script: `benchmarks/secure_fec_binary_envelope.py`. Raw rows:
`benchmarks/secure_fec_binary_envelope_results.jsonl`.

## Question

`AEADTransport`'s default `ntp1-aead://` envelope is Base64URL text, which
expands ciphertext by ~4/3 when used as the payload of Reed-Solomon shards.
How much wire does a binary AEAD envelope save, and does it keep AEAD
authentication, erasure recovery and sequencing intact?

## Format and API (`src/holoneuralese/aead_transport.py`)

- Binary base envelope (`seal_bytes_binary` / `open_bytes_binary`):
  magic `NTAB` (4 B) + version `1` (1 B) + 12 B nonce + ciphertext+tag.
  Header **17 B**; total overhead 17 + 16 B GCM tag = **33 B**.
- Binary sequenced envelope (`seal_sequenced_binary` /
  `open_sequenced_binary`): magic `NTAS` (4 B) + version (1 B) + 8 B
  sequence (little-endian) + 12 B nonce + ciphertext+tag; header **25 B**.
- Both use AES-256-GCM with domain-separated AAD prefixes
  (`ntp1-aead-binary` / binary-seq): a URI envelope cannot be opened as binary
  and vice versa. Version/magic/length/nonce/tag failures and wrong
  key/context/AAD fail closed; sequenced binary uses the same caller-owned
  `ReplayWindow`/`SqliteReplayWindow` acceptance semantics as URI sequenced.
- `secure_fec.py`: `encode_secure_fec_shards`,
  `encode_secure_fec_shards_sequenced`, and packet wrappers accept
  `binary_envelope=False` (default URI unchanged; `True` seals binary before
  sharding). Decoders auto-detect binary/URI and base/sequenced envelopes;
  replay acceptance still happens only after NTP decode.
- CLI `secure-fec-split --binary-envelope` writes binary-enveloped packets;
  `secure-fec-join` auto-detects and reports `envelope_format`.
- MCP tools remain URI-based and unchanged.

## Protocol

`d=1024`, `M=128`, compressed g3 frames (K=16 544 B, K=48 637 B), configs
`rs_8_4`, `rs_8_8`, `rs_16_8`, grouped G=4, one key with unique counter nonces
per message. 20 random individual and grouped full-tolerance erasure patterns
per cell and forged-ciphertext rejection with valid FEC framing were verified.

## Results

| K | config | frame B | URI env B | binary env B | bin/URI env | URI NTF1 B | binary NTF1 B | bin/URI NTF1 | URI grouped B | binary grouped B | binary grouped vs rep×3 | erasure verify |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 16 | rs_8_4 | 544 | 787 | 577 | 0.733× | 1416 | 1104 | 0.780× | 1248 | 936 | 0.574× | 20/20 / 20/20 |
| 16 | rs_8_8 | 544 | 787 | 577 | 0.733× | 1888 | 1472 | 0.780× | 1664 | 1248 | 0.765× | 20/20 / 20/20 |
| 16 | rs_16_8 | 544 | 787 | 577 | 0.733× | 1656 | 1344 | 0.812× | 1320 | 1008 | 0.618× | 20/20 / 20/20 |
| 48 | rs_8_4 | 637 | 911 | 670 | 0.736× | 1596 | 1236 | 0.774× | 1428 | 1068 | 0.559× | 20/20 / 20/20 |
| 48 | rs_8_8 | 637 | 911 | 670 | 0.736× | 2128 | 1648 | 0.774× | 1904 | 1424 | 0.745× | 20/20 / 20/20 |
| 48 | rs_16_8 | 637 | 911 | 670 | 0.736× | 1824 | 1464 | 0.803× | 1488 | 1128 | 0.590× | 20/20 / 20/20 |

- Binary envelope cuts envelope size to **73.3–73.6%** of the URI envelope
  (e.g. 637 B frame: 911 → 670 B) and secure packet sizes by **19–23%**;
  grouped binary secure packets at G=4 are **0.56–0.76×** three-copy
  repetition for all tested configs.
- Sequenced binary envelopes add 8 B over base binary header/framing tests; all
  tampered ciphertexts with valid FEC framing were rejected by AEAD.
- `tests/test_binary_envelope.py` covers roundtrip, domain separation,
  tamper/truncation/magic/version/nonce/AAD/key failures, sequenced replay,
  FEC erasure/grouped/corrupt-skip, and CLI `--binary-envelope` auto-detect.

## Caveats

Owner-run synthetic size/roundtrip study on one host (d=1024/M=128, two loads,
three configs, one key, unique counter nonces); not independent replication.
Binary envelopes are raw bytes for binary transports/FEC and have no URI
Scheme/Base64 self-description; callers must preserve exact bytes and handle
key/nonce uniqueness and replay policy (`SqliteReplayWindow` is local state,
not distributed). AES-GCM requires the optional `[aead]` extra; binary
envelope does not change confidentiality/authentication assumptions or
eliminate length/timing leakage.

## Reproduction

```sh
PYTHONPATH=src python benchmarks/secure_fec_binary_envelope.py
```
