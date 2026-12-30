"""Tests for bounded per-store text-feature caching in episodic memory."""
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import EpisodicMemoryStore


class TestMemoryTextCache(unittest.TestCase):

    def setUp(self):
        tmp = os.environ.get("TMPDIR", tempfile.gettempdir())
        self.db = os.path.join(tmp, f"test_mem_textcache_{os.getpid()}_{id(self)}.sqlite")
        self._cleanup()

    def tearDown(self):
        self._cleanup()

    def _cleanup(self):
        for ext in ("", "-wal", "-shm"):
            if os.path.exists(self.db + ext):
                os.remove(self.db + ext)

    def _seed(self, store):
        rng = np.random.default_rng(0)
        pool = [f"root cause hypothesis {i} latency timeout sku {i % 7}" for i in range(40)]
        roles = [f"role_{j}" for j in range(24)]
        true_idx = rng.choice(len(pool), 24, replace=False)
        other = rng.choice(np.setdiff1d(np.arange(len(pool)), [true_idx[0]]), 9, replace=False)
        cand = [pool[i] for i in [int(true_idx[0]), *other]]
        first_id = None
        for ep in range(2):
            idx = true_idx if ep == 0 else rng.choice(len(pool), 24, replace=False)
            committed = store.commit_episode(
                "s", f"incident analysis {ep}",
                [{"role": roles[j], "concept": pool[int(idx[j])]} for j in range(24)],
            )
            if first_id is None:
                first_id = committed["episode_id"]
        return roles, cand, pool[int(true_idx[0])], first_id

    def test_bounded_lru_and_read_only_vectors(self):
        store = EpisodicMemoryStore(db_path=self.db, text_cache_size=2)
        calls = []
        original = store.encoder.encode_text

        def counting(text, *args, **kwargs):
            calls.append(text)
            return original(text, *args, **kwargs)

        store.encoder.encode_text = counting
        try:
            a = store._encode_text("alpha")
            b = store._encode_text("alpha")
            self.assertIs(a, b)
            self.assertEqual(calls, ["alpha"])
            self.assertFalse(a.flags.writeable)
            with self.assertRaises(ValueError):
                a[0] = 1.0
            store._encode_text("beta")
            self.assertEqual(len(store._text_cache), 2)
            store._encode_text("gamma")
            self.assertEqual(len(store._text_cache), 2)
            self.assertNotIn("alpha", store._text_cache)
            self.assertEqual(calls, ["alpha", "beta", "gamma"])
            # "gamma" is still cached; "alpha" was evicted and is recomputed.
            store._encode_text("gamma")
            self.assertEqual(len(calls), 3)
            store._encode_text("alpha")
            self.assertEqual(len(calls), 4)
            store.clear_text_cache()
            self.assertEqual(len(store._text_cache), 0)
            store.text_cache_size = 0
            store._encode_text("alpha")
            store._encode_text("alpha")
            self.assertEqual(len(calls), 6)
        finally:
            store.close()

    def test_cached_and_uncached_role_recall_match(self):
        writer = EpisodicMemoryStore(db_path=self.db)
        _, cand, true_concept, first_id = self._seed(writer)
        writer.close()
        cached = EpisodicMemoryStore(db_path=self.db, text_cache_size=1024)
        uncached = EpisodicMemoryStore(db_path=self.db, text_cache_size=0)
        try:
            r1 = cached.recall_semantic(
                "incident analysis", role_to_unbind="role_0",
                candidate_concepts=cand, top_k=2,
            )
            r2 = uncached.recall_semantic(
                "incident analysis", role_to_unbind="role_0",
                candidate_concepts=cand, top_k=2,
            )
            self.assertEqual(r1, r2)
            by_id = {hit["episode_id"]: hit for hit in r1}
            self.assertEqual(by_id[first_id]["top_decoded_concept"], true_concept)
            self.assertIn("top_decoded_cosine", by_id[first_id])
        finally:
            cached.close()
            uncached.close()

    def test_repeated_recall_hits_store_cache(self):
        writer = EpisodicMemoryStore(db_path=self.db)
        _, cand, _, _ = self._seed(writer)
        writer.close()
        store = EpisodicMemoryStore(db_path=self.db, text_cache_size=1024)
        calls = []
        original = store.encoder.encode_text

        def counting(text, *args, **kwargs):
            calls.append(text)
            return original(text, *args, **kwargs)

        store.encoder.encode_text = counting
        try:
            first = store.recall_semantic(
                "incident analysis", role_to_unbind="role_0",
                candidate_concepts=cand, top_k=2,
            )
            self.assertGreater(len(calls), 0)
            calls.clear()
            second = store.recall_semantic(
                "incident analysis", role_to_unbind="role_0",
                candidate_concepts=cand, top_k=2,
            )
            self.assertEqual(second, first)
            self.assertEqual(calls, [])
            # A new query/candidate string still encodes and is cached.
            store.recall_semantic(
                "zebra stripes", role_to_unbind="role_0",
                candidate_concepts=["zebra stripes"], top_k=1,
            )
            self.assertGreater(len(calls), 0)
        finally:
            store.close()

    def test_validation_and_clear_on_close(self):
        for bad in (-1, True, 1.5, "4", None):
            with self.assertRaises(ValueError):
                EpisodicMemoryStore(db_path=self.db, text_cache_size=bad)
        store = EpisodicMemoryStore(db_path=self.db, text_cache_size=8)
        store._encode_text("alpha")
        self.assertEqual(len(store._text_cache), 1)
        store.close()
        self.assertEqual(len(store._text_cache), 0)
        # Reopen and use after close still works.
        self.assertEqual(len(store._encode_text("alpha")), store.dim)
        store.close()


if __name__ == "__main__":
    unittest.main()
