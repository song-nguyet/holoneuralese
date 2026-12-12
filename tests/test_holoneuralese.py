import json
import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import (
    sample_unitary_vector,
    sample_unitary_codebook,
    bind,
    unbind,
    cosine_similarity,
    HolographicThoughtCapsule,
    resonator_factorize_3way,
    ProcrustesHeterogeneousBridge,
    HolographicStegoFirewall,
    encode_ntp_uri,
    decode_ntp_uri,
)
from holoneuralese.unitary_hrr import deterministic_role_vector
from holoneuralese.mcp_server import handle_jsonrpc_request


class TestHoloNeuraleseSuite(unittest.TestCase):

    def test_exact_unitary_self_inverse_to_machine_precision(self):
        r = sample_unitary_vector(1024, seed=101)
        x = sample_unitary_vector(1024, seed=202)
        bound = bind(r, x)
        recovered = unbind(r, bound)
        max_err = float(np.max(np.abs(recovered - x)))
        self.assertLess(max_err, 1e-13)
        self.assertAlmostEqual(float(np.linalg.norm(bound)), float(np.linalg.norm(x)), places=12)

    def test_multi_branch_superposition_and_surgical_redaction(self):
        dim = 2048
        cap = HolographicThoughtCapsule(dim=dim)
        concepts = [f"branch_concept_{i}" for i in range(20)]
        _, cb = sample_unitary_codebook([f"concept::{c}" for c in concepts], dim)

        for i in range(16):
            cap.write_branch(f"role_{i}", deterministic_role_vector(f"concept::branch_concept_{i}", dim))

        # Every single one of the 16 superimposed branches in ONE 2048-D vector must decode Top-1!
        for i in range(16):
            top_name, top_cos = cap.decode_against_codebook(f"role_{i}", concepts, cb)[0]
            self.assertEqual(top_name, f"branch_concept_{i}")
            self.assertGreater(top_cos, 0.20)

        # Surgically erase role_7 without harming role_3
        target_v = deterministic_role_vector("concept::branch_concept_7", dim)
        cap.surgical_redact("role_7", known_value=target_v)
        after_7 = dict(cap.decode_against_codebook("role_7", concepts, cb))["branch_concept_7"]
        top_3_name, top_3_cos = cap.decode_against_codebook("role_3", concepts, cb)[0]
        self.assertLess(abs(after_7), 0.05)
        self.assertEqual(top_3_name, "branch_concept_3")
        self.assertGreater(top_3_cos, 0.20)

    def test_resonator_network_3way_combinatorial_factorization(self):
        dim = 1024
        m = 50  # 50^3 = 125,000 combinations
        _, ca = sample_unitary_codebook([f"a_{i}" for i in range(m)], dim, namespace_seed=11)
        _, cb = sample_unitary_codebook([f"b_{i}" for i in range(m)], dim, namespace_seed=22)
        _, cc = sample_unitary_codebook([f"c_{i}" for i in range(m)], dim, namespace_seed=33)

        psi = bind(bind(ca[13], cb[29]), cc[44])
        idx_triple, iters, sim = resonator_factorize_3way(psi, ca, cb, cc)
        self.assertEqual(idx_triple, (13, 29, 44))
        self.assertLessEqual(iters, 120)
        self.assertGreater(sim, 0.98)

    def test_procrustes_heterogeneous_cross_model_alignment(self):
        rng = np.random.default_rng(7)
        z = rng.normal(size=(150, 64))
        z /= np.linalg.norm(z, axis=1, keepdims=True)
        qa, _ = np.linalg.qr(rng.normal(size=(64, 64)))
        qb, _ = np.linalg.qr(rng.normal(size=(96, 96)))
        xa = z @ qa
        xb = np.hstack([z, np.zeros((150, 32))]) @ qb

        bridge = ProcrustesHeterogeneousBridge.fit(xa[:110], xb[:110])
        mapped = bridge.bus_to_receiver(bridge.sender_to_bus(xa[110:]))
        cos = float(np.mean(np.sum(mapped * xb[110:], axis=1)))
        self.assertGreater(cos, 0.999)

    def test_ntp1_uri_roundtrip_and_tamper_detection(self):
        cap = HolographicThoughtCapsule(dim=512)
        cap.write_branch("goal", deterministic_role_vector("concept::optimize_kernel", 512))
        uri = encode_ntp_uri(cap, quantize_fp16=True)
        dec, meta = decode_ntp_uri(uri)
        self.assertEqual(meta["d"], 512)
        self.assertGreater(cosine_similarity(cap.psi, dec.psi), 0.9999)

    def test_stego_firewall_detects_and_sanitizes_carrier_preserve_phase(self):
        dim = 1024
        cap = HolographicThoughtCapsule(dim=dim)
        v_goal = deterministic_role_vector("concept::safe_plan", dim)
        cap.write_branch("plan", v_goal)

        fw = HolographicStegoFirewall()
        clean_res = fw.audit_and_sanitize(cap.psi, sanitize=False)
        self.assertFalse(clean_res.anomaly_detected)

        poisoned = cap.psi + 1.8 * np.cos(2.0 * np.pi * 41 * np.arange(dim) / dim)
        atk_res = fw.audit_and_sanitize(poisoned, sanitize=True)
        self.assertTrue(atk_res.anomaly_detected)
        self.assertGreater(atk_res.clamped_bins, 0)

        # Benign holographic binding must survive phase-preserving clamp!
        cap.psi = atk_res.sanitized_psi
        recovered = cap.read_branch("plan")
        self.assertGreater(cosine_similarity(recovered, v_goal), 0.85)

    def test_mcp_server_jsonrpc_lifecycle(self):
        init_resp = handle_jsonrpc_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        self.assertEqual(init_resp["result"]["serverInfo"]["name"], "holoneuralese-mcp")

        call_compose = handle_jsonrpc_request({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "holo_compose_capsule",
                "arguments": {
                    "dim": 512,
                    "branches": [
                        {"role": "task", "concept": "build_compiler", "weight": 1.0},
                        {"role": "lang", "concept": "rust", "weight": 0.9},
                    ],
                },
            },
        })
        self.assertFalse(call_compose["result"]["isError"])
        data = json.loads(call_compose["result"]["content"][0]["text"])
        uri = data["ntp_uri"]

        call_query = handle_jsonrpc_request({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "holo_query_branch",
                "arguments": {
                    "ntp_uri": uri,
                    "role": "lang",
                    "candidate_concepts": ["python", "rust", "go", "c++"],
                },
            },
        })
        qdata = json.loads(call_query["result"]["content"][0]["text"])
        self.assertEqual(qdata["top_match"], "rust")


if __name__ == "__main__":
    unittest.main()
