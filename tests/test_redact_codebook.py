"""Tests for codebook-guided branch redaction (joint decode + subtract)."""
import json
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import (
    BochnerUnitaryEncoder,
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

    def test_explained_energy_gate_rejects_paraphrase(self):
        enc = BochnerUnitaryEncoder(dim=256)
        names = ["send email", "read file", "delete logs", "deploy service"]
        cb = np.vstack([enc.encode_text(c) for c in names])
        cap = HolographicThoughtCapsule(dim=256)
        cap.write_branch("keep", cb[0])
        cap.write_branch("target", enc.encode_text("send an email"))
        psi_before = cap.psi.copy()
        with self.assertRaises(ValueError):
            cap.redact_role_codebook(
                "target", names, cb, refine_passes=8,
                min_explained_energy=0.99,
            )
        self.assertEqual(cap.manifest_roles, ["keep", "target"])
        np.testing.assert_allclose(cap.psi, psi_before)

        exact = HolographicThoughtCapsule(dim=256)
        exact.write_branch("keep", cb[0])
        exact.write_branch("target", cb[1])
        info = exact.redact_role_codebook(
            "target", names, cb, refine_passes=8,
            min_explained_energy=0.99,
        )
        self.assertEqual(info["concept"], "read file")
        self.assertGreater(info["explained_energy_fraction"], 0.99)
        self.assertEqual(info["remaining_roles"], ["keep"])
        for bad in (0, -0.1, 1.1, True, "0.9"):
            with self.assertRaises(ValueError):
                cap.redact_role_codebook(
                    "target", names, cb, min_explained_energy=bad,
                )

    def test_batch_redaction_matches_single_and_preserves_others(self):
        cap_single, names, cb, roles = self._cap()
        cap_batch, _, _, _ = self._cap()
        target = roles[0]
        single = cap_single.redact_role_codebook(
            target, names, cb, refine_passes=8,
            min_explained_energy=0.9,
        )
        batch = cap_batch.redact_roles_codebook(
            [target], names, cb, refine_passes=8,
            min_explained_energy=0.9,
        )
        self.assertEqual(len(batch["redactions"]), 1)
        item = batch["redactions"][0]
        for field in ("role", "concept"):
            self.assertEqual(item[field], single[field])
        self.assertAlmostEqual(item["cosine"], single["cosine"], places=12)
        self.assertAlmostEqual(
            item["removed_energy_fraction"],
            single["removed_energy_fraction"], places=12,
        )
        self.assertAlmostEqual(
            batch["explained_energy_fraction"],
            single["explained_energy_fraction"], places=12,
        )
        self.assertEqual(batch["remaining_roles"], single["remaining_roles"])
        np.testing.assert_allclose(cap_batch.psi, cap_single.psi, atol=1e-12)

        # Multiple targets in one call equal sequential single-role removal
        # here and preserve every untouched role.
        cap_seq, names2, cb2, roles2 = self._cap()
        cap_multi, _, _, _ = self._cap()
        targets = [roles2[1], roles2[4], roles2[6]]
        for role in targets:
            cap_seq.redact_role_codebook(role, names2, cb2, refine_passes=8)
        multi = cap_multi.redact_roles_codebook(
            targets, names2, cb2, refine_passes=8
        )
        self.assertEqual([r["role"] for r in multi["redactions"]], targets)
        self.assertEqual(multi["remaining_roles"], cap_seq.manifest_roles)
        np.testing.assert_allclose(cap_multi.psi, cap_seq.psi, atol=1e-10)
        remaining = multi["remaining_roles"]
        out = cap_multi.decode_all_residual(remaining, names2, cb2, refine_passes=8)
        for i in range(K):
            if roles2[i] not in targets:
                self.assertEqual(out[roles2[i]][0], names2[i * 3])

    def test_batch_redaction_all_roles_cleans_clean_capsule(self):
        d, m, k = 512, 64, 24
        names = [f"bc{i}" for i in range(m)]
        _, cb = sample_unitary_codebook(names, d, 7)
        roles = [f"br{j}" for j in range(k)]
        ids = np.random.default_rng(77).choice(m, k, replace=False)
        cap = HolographicThoughtCapsule(dim=d, namespace_seed=7)
        for j in range(k):
            cap.write_branch(roles[j], cb[ids[j]])
        e0 = float(cap.psi @ cap.psi)
        result = cap.redact_roles_codebook(
            roles, names, cb, refine_passes=8, min_cosine=0.5,
            min_explained_energy=0.99,
        )
        self.assertEqual(result["remaining_roles"], [])
        self.assertEqual(cap.manifest_roles, [])
        self.assertEqual(
            [item["concept"] for item in result["redactions"]],
            [names[int(i)] for i in ids],
        )
        self.assertGreater(result["removed_energy_fraction"], 0.999999)
        self.assertLess(float((cap.psi @ cap.psi) / e0), 1e-10)
        self.assertEqual(
            [item["role"] for item in result["redactions"]], roles
        )

    def test_batch_redaction_refuses_without_mutation(self):
        cap, names, cb, roles = self._cap()
        psi_before = cap.psi.copy()
        roles_before = list(cap.manifest_roles)
        bad_calls = (
            lambda: cap.redact_roles_codebook([], names, cb),
            lambda: cap.redact_roles_codebook(roles[0], names, cb),
            lambda: cap.redact_roles_codebook([1], names, cb),
            lambda: cap.redact_roles_codebook(["missing"], names, cb),
            lambda: cap.redact_roles_codebook([roles[0], roles[0]], names, cb),
            lambda: cap.redact_roles_codebook(
                [roles[0]], names, cb, min_cosine=2.0
            ),
            lambda: cap.redact_roles_codebook(
                [roles[0]], names, cb, min_explained_energy=0
            ),
            lambda: cap.redact_roles_codebook(
                [roles[0]], names, cb, min_explained_energy=True
            ),
        )
        for call in bad_calls:
            with self.assertRaises(ValueError):
                call()
            self.assertEqual(cap.manifest_roles, roles_before)
            np.testing.assert_array_equal(cap.psi, psi_before)
            np.testing.assert_allclose(cap.psi, psi_before, atol=0.0)

    def test_batch_redaction_energy_gate_rejects_paraphrase(self):
        enc = BochnerUnitaryEncoder(dim=256)
        names = ["send email", "read file", "delete logs", "deploy service"]
        cb = np.vstack([enc.encode_text(c) for c in names])
        cap = HolographicThoughtCapsule(dim=256)
        cap.write_branch("keep", cb[0])
        cap.write_branch("target", enc.encode_text("send an email"))
        psi_before = cap.psi.copy()
        with self.assertRaises(ValueError):
            cap.redact_roles_codebook(
                ["target"], names, cb, refine_passes=8,
                min_explained_energy=0.99,
            )
        self.assertEqual(cap.manifest_roles, ["keep", "target"])
        np.testing.assert_allclose(cap.psi, psi_before)
        exact = HolographicThoughtCapsule(dim=256)
        exact.write_branch("keep", cb[0])
        exact.write_branch("target", cb[1])
        result = exact.redact_roles_codebook(
            ["target"], names, cb, refine_passes=8,
            min_explained_energy=0.99,
        )
        self.assertEqual(result["redactions"][0]["concept"], "read file")
        self.assertGreater(result["explained_energy_fraction"], 0.99)
        self.assertEqual(result["remaining_roles"], ["keep"])

    def test_mcp_semantic_codebook_workflow(self):
        def call(name, args, req_id=1):
            return handle_jsonrpc_request({
                "jsonrpc": "2.0", "id": req_id, "method": "tools/call",
                "params": {"name": name, "arguments": args},
            })

        concepts = ["send email", "read file", "delete logs", "deploy service"]
        comp = call("holo_compose_capsule", {
            "branches": [
                {"role": "goal", "concept": "send email"},
                {"role": "risk", "concept": "read file"},
            ],
            "dim": 256,
            "semantic_rff": True,
        })
        self.assertFalse(comp["result"]["isError"])
        uri = json.loads(comp["result"]["content"][0]["text"])["ntp_uri"]
        query = call("holo_query_branch", {
            "ntp_uri": uri, "role": "goal",
            "candidate_concepts": concepts, "semantic_rff": True,
        }, 2)
        q = json.loads(query["result"]["content"][0]["text"])
        self.assertEqual(q["top_match"], "send email")
        self.assertTrue(q["semantic_rff"])

        dec = call("holo_decode_all", {
            "ntp_uri": uri, "candidate_concepts": concepts,
            "semantic_rff": True, "refine_passes": 8,
        }, 3)
        out = json.loads(dec["result"]["content"][0]["text"])
        self.assertTrue(out["semantic_rff"])
        self.assertEqual(out["decoded"]["goal"]["concept"], "send email")
        self.assertEqual(out["decoded"]["risk"]["concept"], "read file")

        red = call("holo_redact_codebook", {
            "ntp_uri": uri, "role": "risk",
            "candidate_concepts": concepts, "semantic_rff": True,
            "min_explained_energy": 0.99,
        }, 4)
        self.assertFalse(red["result"]["isError"])
        payload = json.loads(red["result"]["content"][0]["text"])
        self.assertTrue(payload["semantic_rff"])
        self.assertEqual(payload["decoded_concept"], "read file")
        self.assertEqual(payload["remaining_roles"], ["goal"])
        self.assertGreater(payload["explained_energy_fraction"], 0.99)
        dec2 = call("holo_decode_all", {
            "ntp_uri": payload["redacted_ntp_uri"],
            "candidate_concepts": concepts, "semantic_rff": True,
            "refine_passes": 8,
        }, 5)
        out2 = json.loads(dec2["result"]["content"][0]["text"])
        self.assertEqual(out2["roles"], ["goal"])
        self.assertEqual(out2["decoded"]["goal"]["concept"], "send email")

        bad = call("holo_decode_all", {
            "ntp_uri": uri, "candidate_concepts": concepts,
            "semantic_rff": "yes",
        }, 6)
        self.assertIn("error", bad)
        bad2 = call("holo_redact_codebook", {
            "ntp_uri": uri, "role": "risk",
            "candidate_concepts": concepts, "min_explained_energy": 0,
        }, 7)
        self.assertIn("error", bad2)

    def test_mcp_batch_codebook_redaction(self):
        def call(name, args, req_id=1):
            return handle_jsonrpc_request({
                "jsonrpc": "2.0", "id": req_id, "method": "tools/call",
                "params": {"name": name, "arguments": args},
            })

        tools = handle_jsonrpc_request({
            "jsonrpc": "2.0", "id": 100, "method": "tools/list",
        })
        tool = next(
            t for t in tools["result"]["tools"]
            if t["name"] == "holo_redact_codebook"
        )
        self.assertIn("roles", tool["inputSchema"]["properties"])
        self.assertNotIn("role", tool["inputSchema"]["required"])
        concepts = ["ship_ft", "timeout_bug", "deploy", "monitor", "other"]
        comp = call("holo_compose_capsule", {
            "branches": [
                {"role": "goal", "concept": "ship_ft"},
                {"role": "risk", "concept": "timeout_bug"},
                {"role": "plan", "concept": "deploy"},
                {"role": "extra", "concept": "monitor"},
            ],
            "dim": 256,
        })
        uri = json.loads(comp["result"]["content"][0]["text"])["ntp_uri"]
        red = call("holo_redact_codebook", {
            "ntp_uri": uri, "roles": ["risk", "plan"],
            "candidate_concepts": concepts,
        }, 2)
        self.assertFalse(red["result"]["isError"])
        payload = json.loads(red["result"]["content"][0]["text"])
        self.assertEqual(
            [r["role"] for r in payload["redactions"]], ["risk", "plan"]
        )
        self.assertEqual(
            [r["decoded_concept"] for r in payload["redactions"]],
            ["timeout_bug", "deploy"],
        )
        self.assertEqual(payload["remaining_roles"], ["goal", "extra"])
        self.assertGreater(payload["removed_energy_fraction"], 0.0)
        self.assertLessEqual(payload["removed_energy_fraction"], 1.0)
        self.assertGreaterEqual(payload["residual_energy_fraction_after"], 0.0)
        self.assertLessEqual(payload["residual_energy_fraction_after"], 1.0)
        dec = call("holo_decode_all", {
            "ntp_uri": payload["redacted_ntp_uri"],
            "candidate_concepts": concepts,
        }, 3)
        out = json.loads(dec["result"]["content"][0]["text"])
        self.assertEqual(out["roles"], ["goal", "extra"])
        self.assertEqual(out["decoded"]["goal"]["concept"], "ship_ft")
        self.assertEqual(out["decoded"]["extra"]["concept"], "monitor")
        # Role/roles selection and validation errors are rejected.
        for bad_args in (
            {"ntp_uri": uri, "candidate_concepts": concepts},
            {"ntp_uri": uri, "role": "risk", "roles": ["plan"],
             "candidate_concepts": concepts},
            {"ntp_uri": uri, "roles": ["risk", "risk"],
             "candidate_concepts": concepts},
            {"ntp_uri": uri, "roles": ["missing"],
             "candidate_concepts": concepts},
        ):
            bad = call("holo_redact_codebook", bad_args, 4)
            self.assertIn("error", bad)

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
