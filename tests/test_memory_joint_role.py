"""Tests for joint cross-talk-cancelled role decoding in episodic recall."""
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import EpisodicMemoryStore, decode_ntp_uri

POOL = [f"root cause hypothesis {i} latency timeout sku {i % 7}" for i in range(60)]
K = 32


class TestMemoryJointRoleDecode(unittest.TestCase):

    def setUp(self):
        tmp = os.environ.get("TMPDIR", tempfile.gettempdir())
        self.db = os.path.join(tmp, f"test_mem_joint_{os.getpid()}_{id(self)}.sqlite")
        self._cleanup()

    def tearDown(self):
        self._cleanup()

    def _cleanup(self):
        for ext in ("", "-wal", "-shm"):
            if os.path.exists(self.db + ext):
                os.remove(self.db + ext)

    def _incident(self):
        # deterministic seeded draw; trial 2 is a pinned cross-talk failure
        # case for plain unbinding (single-role pick is wrong, joint right).
        rng = np.random.default_rng(0)
        for _ in range(3):
            true_idx = rng.choice(len(POOL), K, replace=False)
            other = rng.choice(
                np.setdiff1d(np.arange(len(POOL)), [true_idx[0]]), 9, replace=False
            )
        roles = [f"role_{j}" for j in range(K)]
        branches = [{"role": roles[j], "concept": POOL[true_idx[j]]} for j in range(K)]
        cand = [POOL[i] for i in [int(true_idx[0]), *other]]
        return branches, cand, POOL[int(true_idx[0])]

    def test_joint_role_decode_rescues_cross_talk_case(self):
        branches, cand, true_concept = self._incident()
        store = EpisodicMemoryStore(db_path=self.db)
        try:
            ep = store.commit_episode("s", "incident analysis", branches)
            hits = store.recall_semantic(
                "incident analysis", role_to_unbind="role_0",
                candidate_concepts=cand, top_k=1,
            )
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0]["top_decoded_concept"], true_concept)
            # pin that plain single-role unbinding picks a wrong candidate here
            cap, _ = decode_ntp_uri(ep["ntp_uri"])
            cb = np.vstack([store.encoder.encode_text(c) for c in cand])
            plain = cand[int(np.argmax(cb @ cap.read_branch("role_0")))]
            self.assertNotEqual(plain, true_concept)
        finally:
            store.close()

    def test_unknown_role_falls_back_to_single_role(self):
        branches, cand, _ = self._incident()
        store = EpisodicMemoryStore(db_path=self.db)
        try:
            store.commit_episode("s", "incident analysis", branches)
            hits = store.recall_semantic(
                "incident analysis", role_to_unbind="role_not_in_manifest",
                candidate_concepts=cand, top_k=1,
            )
            self.assertEqual(len(hits), 1)
            self.assertIn(hits[0]["top_decoded_concept"], cand)
            self.assertEqual(hits[0]["unbound_role"], "role_not_in_manifest")
        finally:
            store.close()

    def test_negative_weight_role_ranks_by_absolute_cosine(self):
        store = EpisodicMemoryStore(db_path=self.db)
        try:
            branches = [
                {"role": "cause", "concept": "expired clock skew", "weight": -1.0},
                {"role": "fix", "concept": "refresh token rotation"},
            ]
            store.commit_episode("s", "jwt timeout root cause", branches)
            hits = store.recall_semantic(
                "jwt timeout", role_to_unbind="cause",
                candidate_concepts=["expired clock skew", "database lock"],
                top_k=1,
            )
            self.assertEqual(hits[0]["top_decoded_concept"], "expired clock skew")
        finally:
            store.close()

    def test_single_branch_episode_still_works(self):
        store = EpisodicMemoryStore(db_path=self.db)
        try:
            store.commit_episode(
                "s", "jwt timeout root cause",
                [{"role": "cause", "concept": "expired clock skew"}],
            )
            hits = store.recall_semantic(
                "jwt timeout", role_to_unbind="cause",
                candidate_concepts=["expired clock skew", "database lock"],
                top_k=1,
            )
            self.assertEqual(hits[0]["top_decoded_concept"], "expired clock skew")
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
