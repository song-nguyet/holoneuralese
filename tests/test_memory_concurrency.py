"""Thread-safety smoke test for concurrent commits and recalls."""
import os
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import EpisodicMemoryStore


class TestMemoryConcurrency(unittest.TestCase):

    def test_concurrent_writers_and_readers(self):
        tmp = os.environ.get("TMPDIR", tempfile.gettempdir())
        db = os.path.join(tmp, f"test_mem_conc_{os.getpid()}_{id(self)}.sqlite")
        for ext in ("", "-wal", "-shm"):
            if os.path.exists(db + ext):
                os.remove(db + ext)
        store = EpisodicMemoryStore(db_path=db)
        errors = []

        def writer(tid):
            try:
                for i in range(5):
                    store.commit_episode(
                        f"s{tid}", f"concurrent topic {tid} {i} rust fft",
                        [{"role": "r", "concept": f"concept {tid} {i}"}],
                    )
            except Exception as exc:  # noqa: BLE001 - collecting for assertion
                errors.append(("writer", tid, repr(exc)))

        def reader(tid):
            try:
                for _ in range(6):
                    store.recall_semantic("concurrent rust fft", top_k=3)
            except Exception as exc:  # noqa: BLE001
                errors.append(("reader", tid, repr(exc)))

        try:
            with ThreadPoolExecutor(max_workers=6) as pool:
                futures = [pool.submit(writer, t) for t in range(2)]
                futures += [pool.submit(reader, t) for t in range(2)]
                for fut in futures:
                    fut.result()
            self.assertEqual(errors, [])
            hits = store.recall_semantic("concurrent topic", top_k=100)
            self.assertEqual(len(hits), 10)
        finally:
            store.close()
            for ext in ("", "-wal", "-shm"):
                if os.path.exists(db + ext):
                    os.remove(db + ext)


if __name__ == "__main__":
    unittest.main()
