"""Tests for joint residual decoding (cross-talk cancellation) and the MCP tool."""

import json
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import (
    HolographicThoughtCapsule,
    counting_capacity_bound,
    decode_ntp_uri,
    encode_ntp_uri,
    reconstruct_from_decoded,
    sample_unitary_codebook,
)
from holoneuralese.mcp_server import handle_jsonrpc_request
from holoneuralese.unitary_hrr import deterministic_role_vector


class TestJointResidualDecode(unittest.TestCase):

    def _capsule(self, dim, k, m, seed, weights=None):
        rng = np.random.default_rng(seed)
        names = [f"c{i}" for i in range(m)]
        _, cb = sample_unitary_codebook(names, dim)
        roles = [f"r{i}" for i in range(k)]
        cap = HolographicThoughtCapsule(dim=dim)
        idx = rng.choice(m, k, replace=False)
        ws = weights if weights is not None else rng.uniform(0.5, 1.0, k)
        for i in range(k):
            cap.write_branch(roles[i], cb[idx[i]], float(ws[i]))
        cap, _ = decode_ntp_uri(encode_ntp_uri(cap))
        return cap, names, cb, roles, idx

    def test_joint_decode_beats_single_role_under_load(self):
        dim, k, m = 1024, 64, 256
        names = [f"c{i}" for i in range(m)]
        _, cb = sample_unitary_codebook(names, dim)
        roles = [f"r{i}" for i in range(k)]
        single = joint = 0
        trials = 2
        for seed in range(trials):
            cap, _, _, _, idx = self._capsule(dim, k, m, seed)
            single += sum(
                int(np.argmax(cb @ cap.read_branch(roles[i]))) == idx[i]
                for i in range(k)
            )
            out = cap.decode_all_residual(roles, names, cb)
            joint += sum(out[roles[i]][0] == names[idx[i]] for i in range(k))
            # result must cover the manifest roles
            self.assertEqual(set(out), set(roles))
        # Single-role decoding is ~80% at this load; joint residual decode ~100%.
        self.assertGreaterEqual(joint, single + 2 * k * 0.10)
        self.assertGreaterEqual(joint, 0.9 * trials * k)

    def test_joint_decode_weights_do_not_break_ordering(self):
        dim, k, m = 1024, 32, 256
        cap, names, cb, roles, idx = self._capsule(dim, k, m, seed=7)
        out = cap.decode_all_residual(roles, names, cb)
        for i, r in enumerate(roles):
            name, cos = out[r]
            self.assertEqual(name, names[idx[i]])
            self.assertLessEqual(cos, 1.0)
            self.assertGreater(cos, 0.3)

    def test_checked_gate_rejects_random_capsule(self):
        dim, k, m = 1024, 8, 256
        names = [f"c{i}" for i in range(m)]
        _, cb = sample_unitary_codebook(names, dim)
        rng = np.random.default_rng(3)
        noise = HolographicThoughtCapsule(dim=dim)
        noise.psi = rng.normal(size=dim)
        noise.psi /= np.linalg.norm(noise.psi) * k
        res = noise.decode_all_residual_checked([f"r{i}" for i in range(k)], names, cb)
        self.assertFalse(any(v["accepted"] for v in res.values()))

    def test_checked_gate_accepts_true_branches(self):
        dim, k, m = 1024, 24, 256
        cap, names, cb, roles, idx = self._capsule(dim, k, m, seed=11)
        res = cap.decode_all_residual_checked(roles, names, cb)
        for i, r in enumerate(roles):
            self.assertTrue(res[r]["accepted"])
            self.assertEqual(res[r]["concept"], names[idx[i]])

    def test_refine_passes_improve_hard_load(self):
        dim, k, m = 1024, 128, 256
        rng = np.random.default_rng(0)
        names = [f"c{i}" for i in range(m)]
        _, cb = sample_unitary_codebook(names, dim)
        roles = [f"r{i}" for i in range(k)]
        cap = HolographicThoughtCapsule(dim=dim)
        idx = rng.choice(m, k, replace=False)
        ws = rng.uniform(0.5, 1.0, k)
        for i in range(k):
            cap.write_branch(roles[i], cb[idx[i]], float(ws[i]))
        cap, _ = decode_ntp_uri(encode_ntp_uri(cap))
        greedy = cap.decode_all_residual(roles, names, cb)
        refined = cap.decode_all_residual(roles, names, cb, refine_passes=8)
        g_acc = sum(greedy[roles[i]][0] == names[idx[i]] for i in range(k)) / k
        r_acc = sum(refined[roles[i]][0] == names[idx[i]] for i in range(k)) / k
        self.assertLess(g_acc, 0.7)
        self.assertEqual(r_acc, 1.0)
        # determinism + validation
        refined2 = cap.decode_all_residual(roles, names, cb, refine_passes=8)
        self.assertEqual(refined, refined2)
        for bad in (-1, 1.5, True, "8"):
            with self.assertRaises(ValueError):
                cap.decode_all_residual(roles, names, cb, refine_passes=bad)
        for bad in (-1, 0.5, True, "4"):
            with self.assertRaises(ValueError):
                cap.decode_all_residual(roles, names, cb, restarts=bad)

    def test_restarts_rescue_equal_weight_hard_load(self):
        dim, k, m = 1024, 128, 256
        rng = np.random.default_rng(100)
        names = [f"c{i}" for i in range(m)]
        _, cb = sample_unitary_codebook(names, dim)
        roles = [f"r{i}" for i in range(k)]
        cap = HolographicThoughtCapsule(dim=dim)
        idx = rng.choice(m, k, replace=False)
        for i in range(k):
            cap.write_branch(roles[i], cb[idx[i]], 1.0)
        cap, _ = decode_ntp_uri(encode_ntp_uri(cap))
        refined = cap.decode_all_residual(roles, names, cb, refine_passes=8)
        restarted = cap.decode_all_residual(
            roles, names, cb, refine_passes=8, restarts=4
        )
        r_acc = sum(refined[roles[i]][0] == names[idx[i]] for i in range(k)) / k
        m_acc = sum(restarted[roles[i]][0] == names[idx[i]] for i in range(k)) / k
        self.assertLess(r_acc, 0.6)
        self.assertEqual(m_acc, 1.0)
        # deterministic, and early stop preserves the full-scan solution
        self.assertEqual(
            restarted,
            cap.decode_all_residual(roles, names, cb, refine_passes=8, restarts=4),
        )
        from holoneuralese import unitary_hrr as uhrr
        previous = uhrr._EARLY_STOP_RESTARTS
        uhrr._EARLY_STOP_RESTARTS = False
        try:
            full_scan = cap.decode_all_residual(
                roles, names, cb, refine_passes=8, restarts=4
            )
        finally:
            uhrr._EARLY_STOP_RESTARTS = previous
        self.assertEqual(restarted, full_scan)

    def test_mcp_holo_decode_all_tool(self):
        dim, k, m = 1024, 12, 256
        names = [f"c{i}" for i in range(m)]
        # holo_compose_capsule encodes concept vectors under the "concept::" namespace
        _, cb = sample_unitary_codebook([f"concept::{c}" for c in names], dim)
        cap = HolographicThoughtCapsule(dim=dim)
        roles = [f"role_{i}" for i in range(k)]
        for i in range(k):
            cap.write_branch(roles[i], cb[i], 1.0)
        uri = encode_ntp_uri(cap, quantize_fp16=True)
        resp = handle_jsonrpc_request({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "holo_decode_all",
                "arguments": {
                    "ntp_uri": uri, "candidate_concepts": names, "min_cosine": 0.5,
                    "refine_passes": 8, "restarts": 1,
                },
            },
        })
        self.assertFalse(resp["result"]["isError"])
        payload = json.loads(resp["result"]["content"][0]["text"])
        self.assertEqual(payload["refine_passes"], 8)
        self.assertEqual(payload["restarts"], 1)
        self.assertEqual(payload["energy_tolerance"], 0.99)
        self.assertGreater(payload["explained_energy_fraction"], 0.99)
        self.assertTrue(payload["globally_consistent"])
        self.assertEqual(len(payload["roles"]), k)
        for i, r in enumerate(roles):
            self.assertEqual(payload["decoded"][r]["concept"], names[i])
            self.assertTrue(payload["decoded"][r]["accepted"])
        # invalid energy_tolerance is rejected as invalid params
        bad = handle_jsonrpc_request({
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": "holo_decode_all", "arguments": {
                "ntp_uri": uri, "candidate_concepts": names, "energy_tolerance": 0,
            }},
        })
        self.assertIn("error", bad)

    def test_role_vector_cache_is_read_only_and_stable(self):
        a = deterministic_role_vector("role_x", 256)
        b = deterministic_role_vector("role_x", 256)
        self.assertIs(a, b)
        with self.assertRaises(ValueError):
            a[0] = 1.0

    def test_reconstruct_from_decoded_uses_joint_decode(self):
        dim, k, m = 1024, 64, 256
        cap, names, cb, roles, idx = self._capsule(dim, k, m, seed=23)
        rebuilt, decoded = reconstruct_from_decoded(cap, names, cb)
        self.assertEqual(rebuilt.dim, dim)
        self.assertEqual(len(decoded), k)
        joint_top1 = sum(decoded[roles[i]][0] == names[idx[i]] for i in range(k)) / k
        _, legacy = reconstruct_from_decoded(cap, names, cb, joint=False)
        legacy_top1 = sum(legacy[roles[i]][0] == names[idx[i]] for i in range(k)) / k
        self.assertGreaterEqual(joint_top1, legacy_top1)
        self.assertGreaterEqual(joint_top1, 0.9)

    def test_reconstruct_from_decoded_forwards_refine_passes(self):
        dim, k, m = 1024, 128, 256
        cap, names, cb, roles, idx = self._capsule(dim, k, m, seed=0)
        _, greedy = reconstruct_from_decoded(cap, names, cb)
        _, refined = reconstruct_from_decoded(cap, names, cb, refine_passes=8)
        g_acc = sum(greedy[roles[i]][0] == names[idx[i]] for i in range(k)) / k
        r_acc = sum(refined[roles[i]][0] == names[idx[i]] for i in range(k)) / k
        self.assertLess(g_acc, 0.7)
        self.assertEqual(r_acc, 1.0)

    def test_surgical_redact_drops_role_from_manifest(self):
        cap, names, cb, roles, idx = self._capsule(1024, 8, 64, seed=31)
        before = list(cap.manifest_roles)
        # subtract the exact known branch
        cap.surgical_redact(roles[0], known_value=cb[idx[0]])
        self.assertNotIn(roles[0], cap.manifest_roles)
        self.assertEqual(len(cap.manifest_roles), len(before) - 1)
        # remaining roles still decode via the joint decoder
        out = cap.decode_all_residual(cap.manifest_roles, names, cb)
        for i in range(1, 8):
            self.assertEqual(out[roles[i]][0], names[idx[i]])

    def test_empty_roles_validates_refine_and_restarts(self):
        cap = HolographicThoughtCapsule(dim=16)
        empty_cb = np.zeros((0, 16))
        for kwargs in (
            {"refine_passes": -1},
            {"refine_passes": 257},
            {"refine_passes": True},
            {"restarts": -1},
            {"restarts": 65},
            {"restarts": True},
        ):
            with self.assertRaises(ValueError):
                cap.decode_all_residual_ranked([], [], empty_cb, **kwargs)
        self.assertEqual(cap.decode_all_residual_ranked([], [], empty_cb), {})

    def test_counting_capacity_bound_helper(self):
        self.assertEqual(counting_capacity_bound(1024, 256), 128)
        self.assertEqual(counting_capacity_bound(1024, 512), 113)
        self.assertEqual(counting_capacity_bound(4096, 512), 455)
        self.assertEqual(counting_capacity_bound(2048, 2), 2048)
        for bad_dim, bad_m in ((1025, 16), (2, 16), (1024, 1), (1024, True), (1024, 16.0)):
            with self.assertRaises(ValueError):
                counting_capacity_bound(bad_dim, bad_m)

    def test_negative_weights_and_duplicate_roles(self):
        dim, m = 256, 64
        names = [f"c{i}" for i in range(m)]
        _, cb = sample_unitary_codebook(names, dim)
        roles = [f"r{i}" for i in range(5)]
        cap = HolographicThoughtCapsule(dim=dim)
        for i, w in enumerate([-1.0, 1.0, -0.5, 0.25, 1.0]):
            cap.write_branch(roles[i], cb[i * 3], w)
        out = cap.decode_all_residual(roles, names, cb)
        for i, r in enumerate(roles):
            self.assertEqual(out[r][0], names[i * 3])
        self.assertLess(out[roles[0]][1], 0.0)  # sign preserved in cosine
        with self.assertRaises(ValueError):
            cap.decode_all_residual(["r0", "r0"], names, cb)


if __name__ == "__main__":
    unittest.main()
