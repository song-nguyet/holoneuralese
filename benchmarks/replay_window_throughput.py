"""Throughput of in-memory versus SQLite-persistent replay windows.

Measures per-operation latency for accepting 200 fresh sequences followed by
100 replay/old-sequence attempts (all rejected) with window_size=64, averaged
over 3 fresh-window trials per backend. SQLite uses a connection per call with
BEGIN IMMEDIATE transactions and a temp database file.

Owner-run synthetic microbenchmark on one host; timings depend on CPU, Python/
SQLite versions and storage/filesystem. Not independent replication.

Output: benchmarks/replay_window_throughput_results.jsonl
Run:    PYTHONPATH=src python benchmarks/replay_window_throughput.py
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import (
    PersistentSqliteReplayWindow,
    ReplayWindow,
    SqliteReplayWindow,
)

OUT = os.path.join(
    os.path.dirname(__file__), "replay_window_throughput_results.jsonl"
)
TRIALS = 3
WINDOW_SIZE = 64
FRESH = list(range(200))
REPLAYS = list(range(100))
SEQ = FRESH + REPLAYS
CLEANUP_EXT = ("", "-wal", "-shm", "-journal")


def cleanup(path):
    for ext in CLEANUP_EXT:
        if os.path.exists(path + ext):
            os.remove(path + ext)


def make_window(kind, db_path):
    if kind == "sqlite":
        return SqliteReplayWindow(db_path, window_size=WINDOW_SIZE)
    if kind == "persistent":
        return PersistentSqliteReplayWindow(db_path, window_size=WINDOW_SIZE)
    return ReplayWindow(window_size=WINDOW_SIZE)


def run_backend(kind):
    fresh_ops = []
    replay_ops = []
    for trial in range(TRIALS):
        tmp = os.environ.get("TMPDIR", "/tmp")
        db_path = os.path.join(
            tmp, f"replay_bench_{os.getpid()}_{kind}_{trial}.sqlite"
        )
        if kind != "memory":
            cleanup(db_path)
        window = make_window(kind, db_path)
        t0 = time.perf_counter()
        accepted_fresh = sum(1 for seq in FRESH if window.accept(seq))
        fresh_elapsed = time.perf_counter() - t0
        assert accepted_fresh == len(FRESH)
        if kind != "memory":
            # Reopen the existing database to measure persistent restart state.
            del window
            window = make_window(kind, db_path)
        t0 = time.perf_counter()
        accepted_replays = sum(1 for seq in REPLAYS if window.accept(seq))
        replay_elapsed = time.perf_counter() - t0
        assert accepted_replays == 0
        del window
        if kind != "memory":
            cleanup(db_path)
        fresh_ops.append(fresh_elapsed * 1000.0 / len(FRESH))
        replay_ops.append(replay_elapsed * 1000.0 / len(REPLAYS))
    fresh_mean = sum(fresh_ops) / len(fresh_ops)
    replay_mean = sum(replay_ops) / len(replay_ops)
    combined_mean = (
        fresh_mean * len(FRESH) + replay_mean * len(REPLAYS)
    ) / len(SEQ)
    backend_name = "persistent_sqlite" if kind == "persistent" else kind
    return {
        "experiment": "replay_window_throughput",
        "backend": backend_name,
        "window_size": WINDOW_SIZE,
        "journal_mode": (
            "WAL" if kind == "persistent"
            else "DELETE" if kind == "sqlite"
            else None
        ),
        "operations_per_trial": len(SEQ),
        "fresh_sequences": len(FRESH),
        "accepted_fresh_per_trial": len(FRESH),
        "replay_attempts": len(REPLAYS),
        "accepted_replays_per_trial": 0,
        "trials": TRIALS,
        "fresh_mean_ms_per_op": round(fresh_mean, 6),
        "fresh_ops_per_sec": round(1000.0 / fresh_mean, 1),
        "replay_mean_ms_per_op": round(replay_mean, 6),
        "replay_ops_per_sec": round(1000.0 / replay_mean, 1),
        "mean_ms_per_op": round(combined_mean, 6),
        "ops_per_sec": round(1000.0 / combined_mean, 1),
    }


def main():
    rows = [
        run_backend("memory"),
        run_backend("sqlite"),
        run_backend("persistent"),
    ]
    with open(OUT, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
