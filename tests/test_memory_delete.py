"""Tests for EpisodicMemoryStore.delete_episodes and CLI memory-delete."""
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import EpisodicMemoryStore
from holoneuralese.cli import main


class TestMemoryDelete(unittest.TestCase):

    def setUp(self):
        self.tmp = os.environ.get("TMPDIR", tempfile.gettempdir())
        self.db = os.path.join(self.tmp, f"test_mem_del_{os.getpid()}_{id(self)}.sqlite")
        for ext in ("", "-wal", "-shm"):
            if os.path.exists(self.db + ext):
                os.remove(self.db + ext)

    def tearDown(self):
        for ext in ("", "-wal", "-shm"):
            if os.path.exists(self.db + ext):
                os.remove(self.db + ext)

    def _seed(self, store):
        ids = []
        for i in range(3):
            ep = store.commit_episode(
                f"s{i}", f"topic {i} rust fft code", [{"role": "r", "concept": f"concept {i}"}]
            )
            ids.append(ep["episode_id"])
        return ids

    def test_delete_episodes_and_cache_invalidation(self):
        store = EpisodicMemoryStore(db_path=self.db)
        reader = EpisodicMemoryStore(db_path=self.db)
        try:
            ids = self._seed(store)
            # warm reader cache
            self.assertEqual(len(reader.recall_semantic("rust fft code", top_k=10)), 3)
            res = store.delete_episodes([ids[0], 999])
            self.assertEqual(res, {"deleted": 1, "requested": 2})
            # own cache invalidated
            remaining = store.recall_semantic("rust fft code", top_k=10)
            self.assertEqual(len(remaining), 2)
            self.assertNotIn(ids[0], [h["episode_id"] for h in remaining])
            # external reader sees deletion via data_version
            ext = reader.recall_semantic("rust fft code", top_k=10)
            self.assertEqual(len(ext), 2)
            self.assertNotIn(ids[0], [h["episode_id"] for h in ext])
            for bad in ([], [0], [True], ["1"], "x"):
                with self.assertRaises(ValueError):
                    store.delete_episodes(bad)
        finally:
            store.close()
            reader.close()

    def test_cli_memory_delete(self):
        store = EpisodicMemoryStore(db_path=self.db)
        ids = self._seed(store)
        store.close()
        buf = io.StringIO()
        with redirect_stdout(buf):
            main(["memory-delete", "--db", self.db, "--episode-id", str(ids[1])])
        out = json.loads(buf.getvalue())
        self.assertEqual(out, {"deleted": 1, "requested": 1})
        store = EpisodicMemoryStore(db_path=self.db)
        try:
            self.assertEqual(len(store.recall_semantic("rust fft code", top_k=10)), 2)
        finally:
            store.close()
        err = io.StringIO()
        with redirect_stderr(err), self.assertRaises(SystemExit) as ctx:
            main(["memory-delete", "--db", self.db, "--episode-id", "0"])
        self.assertEqual(ctx.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
