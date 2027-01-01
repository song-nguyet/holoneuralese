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

from holoneuralese import ReplayWindow, SqliteReplayWindow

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


def run_backend(kind):
    total_ops = []
    accepted_counts = []
    for trial in range(TRIALS):
        tmp = os.environ.get("TMPDIR", "/tmp")
        db_path = os.path.join(
            tmp, f"replay_bench_{os.getpid()}_{kind}_{trial}.sqlite"
        )
        if kind == "sqlite":
            cleanup(db_path)
            window = SqliteReplayWindow(db_path, window_size=WINDOW_SIZE)
        else:
            window = ReplayWindow(window_size=WINDOW_SIZE)
        accepted = sum(1 for seq in SEQ if window.accept(seq))
        del window
        accepted_counts.append(accepted)
        if kind == "sqlite":
            # Reopen the existing database to measure persistent restart state.
            window = SqliteReplayWindow(db_path, window_size=WINDOW_SIZE)
        else:
            window = ReplayWindow(window_size=WINDOW_SIZE)
        t0 = time.perf_counter()
        accepted2 = sum(1 for seq in SEQ if window.accept(seq))
        elapsed = time.perf_counter() - t0
        del window
        if kind == "sqlite":
            cleanup(db_path)
        expected_second = 0 if kind == "sqlite" else accepted
        assert accepted2 == expected_second, (kind, accepted2, accepted)
        total_ops.append(elapsed * 1000.0 / len(SEQ))
    mean_ms = sum(total_ops) / len(total_ops)
    return {
        "experiment": "replay_window_throughput",
        "backend": kind,
        "window_size": WINDOW_SIZE,
        "operations_per_trial": len(SEQ),
        "fresh_sequences": len(FRESH),
        "replay_attempts": len(REPLAYS),
        "accepted_per_trial": accepted_counts[0],
        "trials": TRIALS,
        "mean_ms_per_op": round(mean_ms, 6),
        "min_ms_per_op": round(min(total_ops), 6),
        "max_ms_per_op": round(max(total_ops), 6),
        "ops_per_sec": round(1000.0 / mean_ms, 1),
    }


def main():
    rows = [run_backend("memory"), run_backend("sqlite")]
    with open(OUT, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
