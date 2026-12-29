"""High-load episodic role recall uses automatic refinement."""
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import EpisodicMemoryStore

POOL = [f"root cause hypothesis {i} latency timeout sku {i % 7} phase {i % 11}" for i in range(160)]
K = 96


class TestMemoryHighLoadRefine(unittest.TestCase):

    def setUp(self):
        tmp = os.environ.get("TMPDIR", tempfile.gettempdir())
        self.db = os.path.join(tmp, f"test_mem_highload_{os.getpid()}_{id(self)}.sqlite")
        for ext in ("", "-wal", "-shm"):
            if os.path.exists(self.db + ext):
                os.remove(self.db + ext)

    def tearDown(self):
        for ext in ("", "-wal", "-shm"):
            if os.path.exists(self.db + ext):
                os.remove(self.db + ext)

    def _case(self):
        # seeded case where greedy joint picks wrong candidate for role_0
        # while refine8 picks the true concept (verified in the study).
        rng = np.random.default_rng(15)
        true_idx = rng.choice(len(POOL), K, replace=False)
        other = rng.choice(np.setdiff1d(np.arange(len(POOL)), [true_idx[0]]), 9, replace=False)
        cand = [POOL[i] for i in [int(true_idx[0]), *other]]
        roles = [f"role_{j}" for j in range(K)]
        branches = [{"role": roles[j], "concept": POOL[int(true_idx[j])]} for j in range(K)]
        return branches, cand, POOL[int(true_idx[0])]

    def test_auto_refine_recovers_high_load_role(self):
        branches, cand, true_concept = self._case()
        store = EpisodicMemoryStore(db_path=self.db)
        try:
            store.commit_episode("s", "high load incident", branches)
            hits = store.recall_semantic(
                "high load incident", role_to_unbind="role_0",
                candidate_concepts=cand, top_k=1,
            )
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0]["top_decoded_concept"], true_concept)
            # explicit 0 passes reproduces the greedy miss that auto-refine fixes
            greedy = store.recall_semantic(
                "high load incident", role_to_unbind="role_0",
                candidate_concepts=cand, top_k=1, refine_passes=0,
            )
            self.assertNotEqual(greedy[0]["top_decoded_concept"], true_concept)
            # validation
            with self.assertRaises(ValueError):
                store.recall_semantic("x", refine_passes=-1)
            with self.assertRaises(ValueError):
                store.recall_semantic("x", refine_passes=True)
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
