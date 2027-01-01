# SQLite-backed persistent replay window

Date: 2027-01-01. Script: `benchmarks/replay_window_throughput.py`. Raw rows:
`benchmarks/replay_window_throughput_results.jsonl`.

## Question

`ReplayWindow` (`aead_transport.py`) rejects replayed or out-of-window
authenticated sequence numbers, but its state is in-process only: a process
restart or a second receiver forgets accepted sequences. How can we persist
and share replay state locally without changing the sequenced AEAD/FEC API?

## API

`SqliteReplayWindow(db_path, window_size=64, *, timeout=30.0)` implements the
same `accept(sequence) -> bool` interface as `ReplayWindow` and is accepted
wherever `ReplayWindow` is accepted:

- `AEADTransport.open_sequenced(envelope, window, associated_data=...)`
- `decode_secure_ntp_fec_packets_sequenced(...)` /
  `decode_secure_fec_shards_sequenced(...)`

State is one row (`id=1`, `highest`, `bitmap`, `window_size`) in table
`replay_window_state` in the given SQLite file; all instances sharing a
database must use the persisted `window_size`. `:memory:` is rejected because
each operation uses a fresh connection. Each `accept` opens a
connection, runs `BEGIN IMMEDIATE`, reads/updates the row only when the
sequence is accepted, and commits; rollback/close happens on errors. The same
bounded-reordering transition as `ReplayWindow` is shared via
`_advance_replay_state` (window `[1, 4096]`, sequences `[0, 2^64)`). Multiple
instances/processes sharing the database serialize decisions through SQLite
write locking; a failed AEAD/open or rejected sequence does not mutate state.

## Benchmark

`window_size=64`, 200 fresh increasing sequences + 100 replay/old attempts
(all rejected), 3 fresh-window trials per backend on the owner host. The
second 300-operation timed pass reopens the SQLite database (and creates a
fresh in-memory window) before replaying the same trace:

| backend | accepted/trial | mean ms/op | min–max ms/op | ops/sec |
|---|---:|---:|---:|---:|
| memory `ReplayWindow` | 200 | 0.001738 | 0.001712–0.001762 | ~575,447 |
| SQLite `SqliteReplayWindow` | 200 | 0.317956 | 0.298708–0.330150 | ~3,145 |

Persistent state costs about two orders of magnitude more latency than the
in-memory window on this host because each operation uses a connection plus a
`BEGIN IMMEDIATE`/commit transaction with durable SQLite defaults (the
reopened-window pass adds explicit restart persistence). It is intended for
replay defense where restart/cross-instance persistence matters, not
high-throughput packet processing; batching or an embedded store with weaker
durability tradeoffs is not implemented here.

## Caveats

- The SQLite file is trusted local state: protect filesystem permissions and
  avoid filesystems with unsafe locking semantics (e.g. some network mounts).
  The window is not tamper-evident; an attacker who can rewrite the database
  can reset replay state.
- This provides local multi-instance/restart persistence, not cross-machine
  consensus or distributed replay protection.
- Instances opened with a different `window_size` than the persisted state are
  rejected instead of silently reinterpreting the bitmap under a new policy.
- Throughput numbers are owner-run synthetic on one host and depend on
  filesystem/CPU/SQLite settings; not independent replication.
- Sequenced AEAD still requires caller-managed unique nonces per key; use a
  fresh key or coordinated nonce scheme across restarts.

## Reproduction

```sh
PYTHONPATH=src python benchmarks/replay_window_throughput.py
```
