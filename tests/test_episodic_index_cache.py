"""Tests for the episodic-memory vector index cache and invalidation."""
import os
import sqlite3
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import EpisodicMemoryStore


class TestEpisodicIndexCache(unittest.TestCase):

    def setUp(self):
        tmp = os.environ.get("TMPDIR", tempfile.gettempdir())
        self.db = os.path.join(tmp, f"test_ep_cache_{os.getpid()}_{id(self)}.sqlite")
        self._cleanup()

    def tearDown(self):
        self._cleanup()

    def _cleanup(self):
        for ext in ("", "-wal", "-shm"):
            if os.path.exists(self.db + ext):
                os.remove(self.db + ext)

    def _seed(self, store):
        for i in range(12):
            store.commit_episode(
                "s", f"topic {i} rust fft code", [{"role": "r", "concept": f"algo {i} kernel"}]
            )

    def test_cached_and_uncached_recalls_match(self):
        store = EpisodicMemoryStore(db_path=self.db)
        self._seed(store)
        store.close()
        cached = EpisodicMemoryStore(db_path=self.db, index_cache=True)
        uncached = EpisodicMemoryStore(db_path=self.db, index_cache=False)
        for query in ("rust fft code", "topic 3 rust", "unrelated unicorn"):
            r1 = cached.recall_semantic(query, top_k=3)
            r2 = uncached.recall_semantic(query, top_k=3)
            self.assertEqual([x["episode_id"] for x in r1], [x["episode_id"] for x in r2])
            self.assertEqual([x["topic"] for x in r1], [x["topic"] for x in r2])
            for a, b in zip(r1, r2):
                self.assertAlmostEqual(a["semantic_resonance"], b["semantic_resonance"], places=4)
        cached.close()
        uncached.close()

    def test_cache_invalidates_on_external_append(self):
        writer = EpisodicMemoryStore(db_path=self.db)
        reader = EpisodicMemoryStore(db_path=self.db)
        self._seed(writer)
        self.assertLessEqual(reader.recall_semantic("rust fft code", top_k=1)[0]["episode_id"], 12)
        # append from a different store instance
        writer.commit_episode(
            "s2", "special zebra topic", [{"role": "r", "concept": "zebra stripe"}]
        )
        top = reader.recall_semantic("special zebra topic", top_k=1)[0]
        self.assertEqual(top["topic"], "special zebra topic")
        self.assertEqual(top["episode_id"], 13)
        writer.close()
        reader.close()

    def test_cache_invalidates_on_own_commit(self):
        store = EpisodicMemoryStore(db_path=self.db)
        self._seed(store)
        self.assertLessEqual(store.recall_semantic("rust fft code", top_k=1)[0]["episode_id"], 12)
        store.commit_episode("s2", "special unicorn topic", [{"role": "r", "concept": "unicorn"}])
        top = store.recall_semantic("special unicorn topic", top_k=1)[0]
        self.assertEqual(top["topic"], "special unicorn topic")
        self.assertEqual(top["episode_id"], 13)
        store.close()

    def test_malformed_rows_are_skipped_in_both_modes(self):
        store = EpisodicMemoryStore(db_path=self.db)
        self._seed(store)
        conn = sqlite3.connect(self.db)
        try:
            conn.execute(
                "INSERT INTO episodes (session_id, topic, ntp_uri, roles_json, topic_vec_f16, created_at) "
                "VALUES (?,?,?,?,?,?)",
                ("s", "bad blob", "ntp1://x", '{"r":"bad"}', b"\x00" * 7, 1.0),
            )
            conn.execute(
                "INSERT INTO episodes (session_id, topic, ntp_uri, roles_json, topic_vec_f16, created_at) "
                "VALUES (?,?,?,?,?,?)",
                ("s", "bad json", "ntp1://x", "not-json", b"\x00" * (store.dim * 2), 1.0),
            )
            conn.commit()
        finally:
            conn.close()
        cached = EpisodicMemoryStore(db_path=self.db)
        uncached = EpisodicMemoryStore(db_path=self.db, index_cache=False)
        r1 = cached.recall_semantic("rust fft code", top_k=10)
        r2 = uncached.recall_semantic("rust fft code", top_k=10)
        self.assertEqual([x["episode_id"] for x in r1], [x["episode_id"] for x in r2])
        self.assertEqual(len(r1), 10)
        self.assertTrue(all(x["topic"].startswith("topic ") for x in r1))
        store.close()
        cached.close()
        uncached.close()

    def test_mcp_memory_tools_reuse_cached_store(self):
        import json
        from holoneuralese import mcp_server

        old = os.environ.get("HOLONEURALESE_MEMORY_DB")
        os.environ["HOLONEURALESE_MEMORY_DB"] = self.db
        try:
            def call(name, args, req_id=1):
                return mcp_server.handle_jsonrpc_request({
                    "jsonrpc": "2.0", "id": req_id, "method": "tools/call",
                    "params": {"name": name, "arguments": args},
                })

            c1 = call("holo_memory_commit", {
                "session_id": "s1", "topic": "jwt auth timeout",
                "branches": [{"role": "cause", "concept": "expired clock skew"}],
            }, 1)
            self.assertFalse(c1["result"]["isError"])
            q1 = call("holo_memory_recall", {"query_text": "expired jwt auth"}, 2)
            m1 = json.loads(q1["result"]["content"][0]["text"])["matches"]
            self.assertEqual(len(m1), 1)
            c2 = call("holo_memory_commit", {
                "session_id": "s2", "topic": "zebra stripes",
                "branches": [{"role": "cause", "concept": "zebra"}],
            }, 3)
            self.assertFalse(c2["result"]["isError"])
            q2 = call("holo_memory_recall", {"query_text": "zebra stripes"}, 4)
            m2 = json.loads(q2["result"]["content"][0]["text"])["matches"]
            self.assertEqual(m2[0]["topic"], "zebra stripes")
        finally:
            if old is None:
                os.environ.pop("HOLONEURALESE_MEMORY_DB", None)
            else:
                os.environ["HOLONEURALESE_MEMORY_DB"] = old
            store = mcp_server._MEMORY_STORES.pop(self.db, None)
            if store is not None:
                store.close()

    def test_close_then_recall_reopens_and_validates_options(self):
        store = EpisodicMemoryStore(db_path=self.db)
        self._seed(store)
        before = store.recall_semantic("rust fft code", top_k=3)
        store.close()
        after = store.recall_semantic("rust fft code", top_k=3)
        self.assertEqual([x["episode_id"] for x in before], [x["episode_id"] for x in after])
        store.close()
        with self.assertRaises(ValueError):
            EpisodicMemoryStore(db_path=self.db, index_cache="yes")

    def test_cache_invalidates_after_close_and_external_write(self):
        reader = EpisodicMemoryStore(db_path=self.db)
        self._seed(reader)
        self.assertLessEqual(reader.recall_semantic("rust fft code", top_k=1)[0]["episode_id"], 12)
        reader.close()
        writer = EpisodicMemoryStore(db_path=self.db)
        writer.commit_episode(
            "s2", "special zebra topic", [{"role": "r", "concept": "zebra stripe"}]
        )
        writer.close()
        top = reader.recall_semantic("special zebra topic", top_k=1)[0]
        self.assertEqual(top["topic"], "special zebra topic")
        self.assertEqual(top["episode_id"], 13)
        reader.close()


if __name__ == "__main__":
    unittest.main()
