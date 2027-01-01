"""Regression tests for EpisodicMemoryStore input/DB validation."""
import os
import shutil
import sqlite3
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import EpisodicMemoryStore


class TestEpisodicStoreValidation(unittest.TestCase):

    def setUp(self):
        base = os.environ.get("TMPDIR", tempfile.gettempdir())
        self.tmp = tempfile.mkdtemp(prefix="holo_episode_validation_", dir=base)
        self.db = os.path.join(self.tmp, "episodes.sqlite")
        self.default_db = os.path.join(self.tmp, "default.sqlite")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_falsy_non_none_db_path_is_rejected(self):
        previous = os.environ.get("HOLONEURALESE_MEMORY_DB")
        os.environ["HOLONEURALESE_MEMORY_DB"] = self.default_db
        try:
            for bad in ("", 0, False, [], {}):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    EpisodicMemoryStore(db_path=bad)
            self.assertFalse(os.path.exists(self.default_db))
        finally:
            if previous is None:
                os.environ.pop("HOLONEURALESE_MEMORY_DB", None)
            else:
                os.environ["HOLONEURALESE_MEMORY_DB"] = previous

    def test_database_path_and_errors_raise_value_error(self):
        missing_parent = os.path.join(self.tmp, "missing-dir", "episodes.sqlite")
        with self.assertRaises(ValueError):
            EpisodicMemoryStore(db_path=missing_parent)
        with self.assertRaises(ValueError):
            EpisodicMemoryStore(db_path=self.tmp)

    def test_corrupt_created_at_rows_are_handled(self):
        store = EpisodicMemoryStore(db_path=self.db)
        result = store.commit_episode(
            "s1", "topic", [{"role": "r", "concept": "concept"}]
        )
        store.close()
        conn = sqlite3.connect(self.db)
        try:
            with conn:
                conn.execute(
                    "UPDATE episodes SET created_at='not-a-timestamp' WHERE id=?",
                    (result["episode_id"],),
                )
        finally:
            conn.close()
        reopened = EpisodicMemoryStore(db_path=self.db)
        self.addCleanup(reopened.close)
        self.assertEqual(reopened.list_episodes(), [])
        stats = reopened.stats()
        self.assertEqual(stats["episodes"], 1)
        self.assertEqual(stats["sessions"], 1)
        self.assertIsNone(stats["earliest_created_at"])
        self.assertIsNone(stats["latest_created_at"])

    def test_episode_branch_weight_overflow_is_value_error(self):
        store = EpisodicMemoryStore(db_path=self.db)
        self.addCleanup(store.close)
        with self.assertRaises(ValueError):
            store.commit_episode(
                "s1", "topic",
                [{"role": "r", "concept": "concept", "weight": 10**400}],
            )

    def test_deeply_nested_roles_json_is_skipped_on_recall_and_export(self):
        store = EpisodicMemoryStore(db_path=self.db)
        self.addCleanup(store.close)
        result = store.commit_episode(
            "s1", "topic", [{"role": "r", "concept": "concept"}]
        )
        store.close()
        nested = "[" * 100000 + "]" * 100000
        conn = sqlite3.connect(self.db)
        try:
            with conn:
                conn.execute(
                    "UPDATE episodes SET roles_json=? WHERE id=?",
                    (nested, result["episode_id"]),
                )
        finally:
            conn.close()
        reopened = EpisodicMemoryStore(db_path=self.db)
        self.addCleanup(reopened.close)
        self.assertEqual(reopened.recall_semantic("topic", top_k=5), [])
        self.assertEqual(reopened.export_records(), [])


if __name__ == "__main__":
    unittest.main()
