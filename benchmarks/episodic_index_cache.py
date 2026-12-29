"""Benchmark the episodic-memory vector index cache.

Commits N seeded episodes, then times ``recall_semantic`` with the in-memory
index cache disabled vs enabled (warm) and verifies the returned top-k ids
match.  Also checks that an external append invalidates the cached index.

Run:  PYTHONPATH=src python benchmarks/episodic_index_cache.py
"""
import json
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import EpisodicMemoryStore

OUT = os.path.join(os.path.dirname(__file__), "episodic_index_cache_results.jsonl")


def run(n=1000, dim=1024):
    tmp = os.environ.get("TMPDIR", tempfile.gettempdir())
    db = os.path.join(tmp, f"bench_ep_cache_{os.getpid()}.sqlite")
    for ext in ("", "-wal", "-shm"):
        if os.path.exists(db + ext):
            os.remove(db + ext)
    writer = EpisodicMemoryStore(db_path=db, dim=dim)
    for i in range(n):
        writer.commit_episode("s", f"topic {i} rust fft code", [{"role": "r", "concept": f"algo {i} kernel"}])
    writer.close()

    cached = EpisodicMemoryStore(db_path=db, dim=dim, index_cache=True)
    uncached = EpisodicMemoryStore(db_path=db, dim=dim, index_cache=False)
    cached.recall_semantic("rust fft code", top_k=5)
    r_off = uncached.recall_semantic("rust fft code", top_k=5)
    r_on = cached.recall_semantic("rust fft code", top_k=5)
    same_ids = [x["episode_id"] for x in r_off] == [x["episode_id"] for x in r_on]

    def bench(fn, reps):
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        return (time.perf_counter() - t0) / reps * 1000.0

    use_off = bench(lambda: uncached.recall_semantic("rust fft code", top_k=5), 10)
    use_on = bench(lambda: cached.recall_semantic("rust fft code", top_k=5), 100)

    # external append must be visible to the cached store
    other = EpisodicMemoryStore(db_path=db, dim=dim)
    other.commit_episode("s2", "external zebra topic", [{"role": "r", "concept": "zebra"}])
    r_new = cached.recall_semantic("external zebra topic", top_k=1)

    row = {
        "n_episodes": n, "dim": dim,
        "uncached_ms": round(use_off, 2), "cached_ms": round(use_on, 2),
        "speedup": round(use_off / max(use_on, 1e-9), 1),
        "same_topk_ids": same_ids,
        "external_append_visible": r_new[0]["episode_id"] == n + 1,
    }
    cached.close()
    uncached.close()
    other.close()
    for ext in ("", "-wal", "-shm"):
        if os.path.exists(db + ext):
            os.remove(db + ext)
    return row


def main():
    rows = [run(1000)]
    with open(OUT, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
