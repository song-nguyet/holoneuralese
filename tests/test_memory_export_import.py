"""Tests for episodic memory JSONL export/import."""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import EpisodicMemoryStore


class TestMemoryExportImport(unittest.TestCase):

    def setUp(self):
        self.tmp = os.environ.get("TMPDIR", tempfile.gettempdir())
        tag = f"{os.getpid()}_{id(self)}"
        self.db1 = os.path.join(self.tmp, f"test_exp1_{tag}.sqlite")
        self.db2 = os.path.join(self.tmp, f"test_exp2_{tag}.sqlite")
        self.jsonl = os.path.join(self.tmp, f"test_exp_{tag}.jsonl")
        self._cleanup()

    def tearDown(self):
        self._cleanup()

    def _cleanup(self):
        for p in (self.db1, self.db2):
            for ext in ("", "-wal", "-shm"):
                if os.path.exists(p + ext):
                    os.remove(p + ext)
        if os.path.exists(self.jsonl):
            os.remove(self.jsonl)

    def _seed(self, store):
        e1 = store.commit_episode(
            "s1", "jwt auth timeout",
            [{"role": "cause", "concept": "expired clock skew"},
             {"role": "fix", "concept": "refresh token rotation"}],
        )
        e2 = store.commit_episode(
            "s2", "rust fft kernel",
            [{"role": "cause", "concept": "cache line alignment"}],
        )
        return e1, e2

    def test_export_import_roundtrip_is_idempotent(self):
        src = EpisodicMemoryStore(db_path=self.db1)
        e1, e2 = self._seed(src)
        exported = src.export_jsonl(self.jsonl)
        self.assertEqual(exported, 2)
        with open(self.jsonl, encoding="utf-8") as fh:
            lines = [json.loads(line) for line in fh if line.strip()]
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[0]["topic"], "jwt auth timeout")

        dst = EpisodicMemoryStore(db_path=self.db2)
        res = dst.import_jsonl(self.jsonl)
        self.assertEqual(res, {"imported": 2, "skipped_invalid": 0, "skipped_duplicate": 0})
        hits = dst.recall_semantic("jwt auth timeout", role_to_unbind="cause",
                                   candidate_concepts=["expired clock skew", "cache line alignment"],
                                   top_k=1)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["topic"], "jwt auth timeout")
        self.assertEqual(hits[0]["top_decoded_concept"], "expired clock skew")
        # re-import is a no-op
        res2 = dst.import_jsonl(self.jsonl)
        self.assertEqual(res2, {"imported": 0, "skipped_invalid": 0, "skipped_duplicate": 2})
        self.assertEqual(len(dst.recall_semantic("jwt auth timeout", top_k=10)), 2)
        src.close(); dst.close()

    def test_export_subset_and_invalid_lines_are_skipped(self):
        src = EpisodicMemoryStore(db_path=self.db1)
        e1, e2 = self._seed(src)
        self.assertEqual(src.export_jsonl(self.jsonl, episode_ids=[e2["episode_id"]]), 1)
        with open(self.jsonl, encoding="utf-8") as fh:
            good_line = fh.read().strip()
        bad_lines = [
            "{not json",
            json.dumps({"session_id": "s", "topic": "t", "ntp_uri": "ntp1://bad", "roles": {"r": "c"}}),
            json.dumps({"session_id": "s", "topic": "t", "ntp_uri": e1["ntp_uri"], "roles": []}),
            json.dumps({"session_id": "s", "topic": "t", "ntp_uri": e1["ntp_uri"], "roles": {"r": "c"}, "created_at": "bad"}),
            # roles key set does not match the capsule manifest
            json.dumps({"session_id": "s", "topic": "t", "ntp_uri": e1["ntp_uri"], "roles": {"other_role": "c"}}),
            # unknown record fields do not match the exported-record schema
            json.dumps({**json.loads(good_line), "unexpected": "x"}),
            "[]",
        ]
        with open(self.jsonl, "w", encoding="utf-8") as fh:
            fh.write(good_line + "\n")
            for line in bad_lines:
                fh.write(line + "\n")
        dst = EpisodicMemoryStore(db_path=self.db2)
        res = dst.import_jsonl(self.jsonl)
        self.assertEqual(res["imported"], 1)
        self.assertEqual(res["skipped_invalid"], len(bad_lines))
        self.assertEqual(res["skipped_duplicate"], 0)
        hits = dst.recall_semantic("rust fft kernel", top_k=5)
        self.assertEqual([h["topic"] for h in hits], ["rust fft kernel"])
        src.close(); dst.close()

    def test_invalid_arguments(self):
        store = EpisodicMemoryStore(db_path=self.db1)
        with self.assertRaises(ValueError):
            store.export_jsonl("")
        with self.assertRaises(ValueError):
            store.export_jsonl(self.jsonl, episode_ids=[])
        with self.assertRaises(ValueError):
            store.import_jsonl("")
        store.close()


if __name__ == "__main__":
    unittest.main()
