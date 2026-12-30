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
