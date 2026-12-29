import unittest

import numpy as np

from holoneuralese import (
    HolographicThoughtCapsule,
    bind,
    decode_capsule_robust,
    sample_unitary_codebook,
    winsorize_channel_impulses,
)
from holoneuralese.unitary_hrr import deterministic_role_vector


class TestChannelRobust(unittest.TestCase):
    def test_clips_sparse_impulse_without_mutating_input(self):
        rng = np.random.default_rng(20300102)
        clean = rng.normal(0, 1, 1024)
        damaged = clean.copy()
        damaged[[17, 811]] += [100.0, -100.0]
        fixed = winsorize_channel_impulses(damaged, 4.0)
        self.assertTrue(np.array_equal(damaged[[17, 811]], [clean[17] + 100, clean[811] - 100]))
        self.assertLess(np.linalg.norm(fixed - clean), np.linalg.norm(damaged - clean))
        self.assertLessEqual(np.max(np.abs(fixed - np.median(fixed))), 5.0)

    def test_rejects_invalid_vectors_and_thresholds(self):
        for vector in (np.zeros((2, 2)), np.array([0.0, np.nan, 0.0, 1.0])):
            with self.assertRaises(ValueError):
                winsorize_channel_impulses(vector)
        with self.assertRaises(ValueError):
            winsorize_channel_impulses(np.ones(8), 0)

    def test_robust_joint_receiver_recovers_from_burst(self):
        d, n, k, seed = 1024, 128, 48, 20300102
        names = [f"space-concept-{i}" for i in range(n)]
        _, cb = sample_unitary_codebook(names, d, seed)
        roles = [f"space-role-{j}" for j in range(k)]
        rng = np.random.default_rng(seed)
        ids = rng.choice(n, k, replace=False)
        x = sum((bind(deterministic_role_vector(roles[j], d, seed), cb[ids[j]])
                 for j in range(k)), np.zeros(d))
        rms = np.linalg.norm(x) / np.sqrt(d)
        i = int(rng.integers(d - 16))
        y = x.copy()
        y[i:i + 16] += rng.choice([-1.0, 1.0]) * 12 * rms
        cap = HolographicThoughtCapsule(dim=d, namespace_seed=seed)
        cap.psi = y
        raw = cap.decode_all_residual(roles, names, cb)
        raw_acc = sum(raw[roles[j]][0] == names[ids[j]] for j in range(k)) / k
        robust = decode_capsule_robust(cap, names, cb, roles, sigma_limit=4.0)
        rob_acc = sum(robust[roles[j]][0] == names[ids[j]] for j in range(k)) / k
        self.assertLess(raw_acc, 0.7)
        self.assertEqual(rob_acc, 1.0)
        checked = decode_capsule_robust(
            cap, names, cb, roles, sigma_limit=4.0, min_cosine=0.05
        )
        for j in range(k):
            self.assertEqual(checked[roles[j]]["concept"], names[ids[j]])
            self.assertTrue(checked[roles[j]]["accepted"])

    def test_mcp_decode_all_accepts_winsorize_sigma(self):
        import json
        from holoneuralese.mcp_server import handle_jsonrpc_request

        def call(name, args, req_id=1):
            return handle_jsonrpc_request({
                "jsonrpc": "2.0", "id": req_id, "method": "tools/call",
                "params": {"name": name, "arguments": args},
            })

        comp = call("holo_compose_capsule", {
            "branches": [{"role": "goal", "concept": "ship_ft"},
                         {"role": "risk", "concept": "timeout_bug"}],
            "dim": 256,
        })
        uri = json.loads(comp["result"]["content"][0]["text"])["ntp_uri"]
        dec = call("holo_decode_all", {
            "ntp_uri": uri,
            "candidate_concepts": ["ship_ft", "timeout_bug", "other"],
            "winsorize_sigma": 4.0,
        }, 2)
        self.assertFalse(dec["result"]["isError"])
        payload = json.loads(dec["result"]["content"][0]["text"])
        self.assertEqual(payload["winsorize_sigma"], 4.0)
        self.assertEqual(payload["decoded"]["goal"]["concept"], "ship_ft")
        self.assertEqual(payload["decoded"]["risk"]["concept"], "timeout_bug")
        bad = call("holo_decode_all", {
            "ntp_uri": uri, "candidate_concepts": ["ship_ft"], "winsorize_sigma": -1,
        }, 3)
        self.assertIn("error", bad)


if __name__ == "__main__":
    unittest.main()
