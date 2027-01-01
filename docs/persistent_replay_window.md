# SQLite-backed persistent replay window

Date: 2027-01-01. Script: `benchmarks/replay_window_throughput.py`. Raw rows:
`benchmarks/replay_window_throughput_results.jsonl`.

## Question

`ReplayWindow` (`aead_transport.py`) rejects replayed or out-of-window
authenticated sequence numbers, but its state is in-process only: a process
restart or a second receiver forgets accepted sequences. How can we persist
and share replay state locally without changing the sequenced AEAD/FEC API?

## API

Two classes implement the same persistent interface:

- `SqliteReplayWindow(db_path, window_size=64, *, timeout=30.0)`: opens a
  SQLite connection per `accept` (default DELETE journal mode); state table
  `replay_window_state`. Existing, simple/slow path.
- `PersistentSqliteReplayWindow(db_path, window_size=64, *, timeout=30.0,
  journal_mode="WAL")` (subclass of `ReplayWindow`, so accepted everywhere a
  replay window is accepted): keeps one cached SQLite connection per instance
  (`check_same_thread=False` guarded by a lock), sets `WAL` by default, and
  uses the same `replay_window_state` schema/state table. Call `close()` when
  done (`__del__` closes best-effort). One cached connection is not
  fork-shared; create an instance per process/thread group. Because the state
  table is shared, operators can switch between the two classes on one
  database without losing replay state (the cached class sets WAL mode).

Both implement the same `accept(sequence) -> bool` interface as `ReplayWindow`
and are accepted wherever `ReplayWindow` is accepted:

- `AEADTransport.open_sequenced(envelope, window, associated_data=...)`
- `decode_secure_ntp_fec_packets_sequenced(...)` /
  `decode_secure_fec_shards_sequenced(...)`

State is one row (`id=1`, `highest`, `bitmap`, `window_size`) in table
`replay_window_state` in the given SQLite file (shared by both window classes);
all instances sharing a database must use the persisted `window_size`.
`:memory:` is rejected because each operation uses a fresh connection. Each
`accept` opens a connection, runs `BEGIN IMMEDIATE`, reads/updates the row only
when the sequence is accepted, and commits; rollback/close happens on errors. The same
bounded-reordering transition as `ReplayWindow` is shared via
`_advance_replay_state` (window `[1, 4096]`, sequences `[0, 2^64)`). Multiple
instances/processes sharing the database serialize decisions through SQLite
write locking; a failed AEAD/open or rejected sequence does not mutate state.

### Cached-connection variant

`PersistentSqliteReplayWindow(db_path, window_size=64, *, timeout=30.0,
journal_mode="WAL")` (`src/holoneuralese/persistent_replay.py`, subclass of
`ReplayWindow` so all sequenced APIs accept it) stores state in a separate
`persistent_replay_state` table and keeps one connection open per instance
(`check_same_thread=False`, guarded by the instance lock). It uses WAL journal
mode by default and one `BEGIN IMMEDIATE` transaction per `accept`; `close()`
releases the connection (also best-effort in `__del__`). Do not mix the two
window classes on one database file (separate tables); both preserve local
restart/cross-instance semantics. WAL creates `-wal`/`-shm` sidecar files.

## Benchmark

`window_size=64`, 3 fresh-window trials per backend on the owner host:
each trial times 200 fresh increasing accepts (all accepted), then reopens the
SQLite database (for memory the window keeps state) and times 100 stale/replay
attempts (all rejected).

| backend | fresh ms/op | fresh ops/s | replay-reject ms/op | replay ops/s | combined ms/op | combined ops/s |
|---|---:|---:|---:|---:|---:|---:|
| memory `ReplayWindow` | 0.001844 | ~542,156 | 0.000989 | ~1,011,146 | 0.001559 | ~641,307 |
| `SqliteReplayWindow` | 4.984072 | ~200.6 | 0.293060 | ~3,412 | 3.420401 | ~292.4 |
| `PersistentSqliteReplayWindow` (WAL, cached conn) | **0.734699** | **~1,361** | **0.019693** | **~50,780** | **0.496364** | **~2,015** |

The cached-connection WAL variant accepts fresh sequences ~6.8× faster and
rejects replays ~15× faster than the per-call-connection `SqliteReplayWindow`
on this run (~6.9× combined); it remains much slower than the in-memory
window because each accepted sequence still commits a durable SQLite
transaction. It is intended for replay defense where restart/cross-instance
persistence matters, not high-throughput packet processing. Host load shifts
absolute numbers between runs; ratios are from the same run.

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
