"""Tests for codebook-guided branch redaction (joint decode + subtract)."""
import json
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import (
    HolographicThoughtCapsule,
    decode_ntp_uri,
    encode_ntp_uri,
    sample_unitary_codebook,
)
from holoneuralese.mcp_server import handle_jsonrpc_request

DIM, M, K = 512, 64, 8


class TestRedactRoleCodebook(unittest.TestCase):

    def _cap(self):
        names = [f"c{i}" for i in range(M)]
        _, cb = sample_unitary_codebook(names, DIM)
        roles = [f"r{i}" for i in range(K)]
        cap = HolographicThoughtCapsule(dim=DIM)
        for i in range(K):
            cap.write_branch(roles[i], cb[i * 3], 1.0)
        cap, _ = decode_ntp_uri(encode_ntp_uri(cap))
        return cap, names, cb, roles

    def test_redact_removes_branch_and_preserves_others(self):
        cap, names, cb, roles = self._cap()
        info = cap.redact_role_codebook(roles[0], names, cb, refine_passes=8)
        self.assertEqual(info["role"], roles[0])
        self.assertEqual(info["concept"], names[0])
        self.assertNotIn(roles[0], cap.manifest_roles)
        self.assertEqual(len(cap.manifest_roles), K - 1)
        self.assertGreater(info["removed_energy_fraction"], 0.0)
        out = cap.decode_all_residual(cap.manifest_roles, names, cb, refine_passes=8)
        for i in range(1, K):
            self.assertEqual(out[roles[i]][0], names[i * 3])
        with self.assertRaises(ValueError):
            cap.redact_role_codebook("role_not_present", names, cb)

    def test_refuses_low_confidence_or_zero_psi(self):
        cap, names, cb, roles = self._cap()
        cap.psi = np.zeros(DIM)
        with self.assertRaises(ValueError):
            cap.redact_role_codebook(roles[0], names, cb, refine_passes=0)
        with self.assertRaises(ValueError):
            cap.redact_role_codebook(roles[0], names, cb, refine_passes=300)
        # manifest role cannot be missing after failure (psi untouched)
        self.assertIn(roles[0], cap.manifest_roles)

    def test_joint_fit_redaction_cleans_all_branches(self):
        d, m, k = 512, 64, 24
        names = [f"jc{i}" for i in range(m)]
        _, cb = sample_unitary_codebook(names, d, 7)
        roles = [f"jr{j}" for j in range(k)]
        ids = np.random.default_rng(42).choice(m, k, replace=False)

        def build():
            cap = HolographicThoughtCapsule(dim=d, namespace_seed=7)
            for j in range(k):
                cap.write_branch(roles[j], cb[ids[j]])
            return cap

        cap = build()
        e0 = float(cap.psi @ cap.psi)
        while cap.manifest_roles:
            target = cap.manifest_roles[0]
            info = cap.redact_role_codebook(target, names, cb, refine_passes=8)
            self.assertEqual(info["concept"], names[ids[roles.index(target)]])
        self.assertEqual(cap.manifest_roles, [])
        joint_residual = float(cap.psi @ cap.psi) / e0
        self.assertLess(joint_residual, 1e-10)

        # Legacy raw-projection loop on the same capsule leaves measurable
        # cross-talk residual (regression contrast for the fitted amplitude).
        legacy = build()
        while legacy.manifest_roles:
            target = legacy.manifest_roles[0]
            checked = legacy.decode_all_residual_checked(
                list(legacy.manifest_roles), names, cb, refine_passes=8
            )
            idx = names.index(checked[target]["concept"])
            legacy.surgical_redact(target, known_value=cb[idx])
        legacy_residual = float(legacy.psi @ legacy.psi) / e0
        self.assertGreater(legacy_residual, 1e-3)

    def test_surgical_redact_known_amplitude(self):
        d = 64
        names = [f"sa{i}" for i in range(8)]
        _, cb = sample_unitary_codebook(names, d, 7)
        cap = HolographicThoughtCapsule(dim=d, namespace_seed=7)
        cap.write_branch("keep", cb[1])
        cap.write_branch("drop", cb[0])
        cap.surgical_redact("drop", known_value=cb[0], known_amplitude=1.0)
        self.assertEqual(cap.manifest_roles, ["keep"])
        self.assertLess(np.linalg.norm(cap.read_branch("keep") - cb[1]), 1e-12)
        with self.assertRaises(ValueError):
            cap.surgical_redact("keep", known_value=cb[1], known_amplitude=True)
        with self.assertRaises(ValueError):
            cap.surgical_redact("keep", known_value=cb[1], known_amplitude=float("nan"))
        with self.assertRaises(ValueError):
            cap.surgical_redact("keep", known_amplitude=1.0)
        with self.assertRaises(ValueError):
            cap.surgical_redact(
                "keep", known_value=cb[1], known_amplitude=1.0,
                subspace_basis=np.eye(d, 1),
            )

    def test_mcp_codebook_redaction(self):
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
        red = call("holo_redact_codebook", {
            "ntp_uri": uri, "role": "risk",
            "candidate_concepts": ["ship_ft", "timeout_bug", "other"],
        }, 2)
        self.assertFalse(red["result"]["isError"])
        payload = json.loads(red["result"]["content"][0]["text"])
        self.assertEqual(payload["decoded_concept"], "timeout_bug")
        self.assertEqual(payload["remaining_roles"], ["goal"])
        dec = call("holo_decode_all", {
            "ntp_uri": payload["redacted_ntp_uri"],
            "candidate_concepts": ["ship_ft", "timeout_bug", "other"],
        }, 3)
        out = json.loads(dec["result"]["content"][0]["text"])
        self.assertEqual(out["roles"], ["goal"])
        self.assertEqual(out["decoded"]["goal"]["concept"], "ship_ft")
        bad = call("holo_redact_codebook", {
            "ntp_uri": uri, "role": "risk",
            "candidate_concepts": ["ship_ft", "timeout_bug"], "semantic_rff": True,
        }, 4)
        self.assertIn("error", bad)
        bad2 = call("holo_redact_codebook", {
            "ntp_uri": uri, "role": "risk",
        }, 5)
        self.assertIn("error", bad2)


if __name__ == "__main__":
    unittest.main()
