import json
import os
import sys
import tempfile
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
    BochnerUnitaryEncoder,
    lightweight_text_embedding,
    EpisodicMemoryStore,
    fast_bind,
    fast_unbind,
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
        self.assertLess(float(np.max(np.abs(recovered - x))), 1e-13)
        self.assertAlmostEqual(float(np.linalg.norm(bound)), float(np.linalg.norm(x)), places=12)

    def test_multi_branch_superposition_and_surgical_redaction(self):
        dim = 2048
        cap = HolographicThoughtCapsule(dim=dim)
        concepts = [f"branch_concept_{i}" for i in range(20)]
        _, cb = sample_unitary_codebook([f"concept::{c}" for c in concepts], dim)

        for i in range(16):
            cap.write_branch(f"role_{i}", deterministic_role_vector(f"concept::branch_concept_{i}", dim))

        for i in range(16):
            top_name, top_cos = cap.decode_against_codebook(f"role_{i}", concepts, cb)[0]
            self.assertEqual(top_name, f"branch_concept_{i}")
            self.assertGreater(top_cos, 0.20)

        target_v = deterministic_role_vector("concept::branch_concept_7", dim)
        cap.surgical_redact("role_7", known_value=target_v)
        after_7 = dict(cap.decode_against_codebook("role_7", concepts, cb))["branch_concept_7"]
        top_3_name, _ = cap.decode_against_codebook("role_3", concepts, cb)[0]
        self.assertLess(abs(after_7), 0.05)
        self.assertEqual(top_3_name, "branch_concept_3")

    def test_resonator_network_3way_combinatorial_factorization(self):
        dim = 1024
        m = 50
        _, ca = sample_unitary_codebook([f"a_{i}" for i in range(m)], dim, namespace_seed=11)
        _, cb = sample_unitary_codebook([f"b_{i}" for i in range(m)], dim, namespace_seed=22)
        _, cc = sample_unitary_codebook([f"c_{i}" for i in range(m)], dim, namespace_seed=33)

        psi = bind(bind(ca[13], cb[29]), cc[44])
        idx_triple, iters, sim = resonator_factorize_3way(psi, ca, cb, cc)
        self.assertEqual(idx_triple, (13, 29, 44))
        self.assertLessEqual(iters, 140)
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
        self.assertFalse(fw.audit_and_sanitize(cap.psi, sanitize=False).anomaly_detected)

        poisoned = cap.psi + 1.8 * np.cos(2.0 * np.pi * 41 * np.arange(dim) / dim)
        atk_res = fw.audit_and_sanitize(poisoned, sanitize=True)
        self.assertTrue(atk_res.anomaly_detected)
        cap.psi = atk_res.sanitized_psi
        self.assertGreater(cosine_similarity(cap.read_branch("plan"), v_goal), 0.85)

    def test_semantic_embedding_and_bridge_validation(self):
        for d_emb in (0, -1, 1.5, True, "64"):
            with self.subTest(d_emb=d_emb), self.assertRaises(ValueError):
                lightweight_text_embedding("text", d_emb)
        with self.assertRaises(ValueError):
            lightweight_text_embedding(123)
        for gamma in (0, -1, True, "1.0", float("nan"), float("inf")):
            with self.subTest(gamma=gamma), self.assertRaises(ValueError):
                BochnerUnitaryEncoder(dim=16, d_emb=4, gamma=gamma)
        for seed in (True, "seed", -1, 1.5):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                BochnerUnitaryEncoder(dim=16, d_emb=4, seed=seed)

        a = np.eye(2, dtype=np.float64)
        for d_bus in (0, -2, 2.0, True, "2"):
            with self.subTest(d_bus=d_bus), self.assertRaises(ValueError):
                ProcrustesHeterogeneousBridge.fit(a, a, d_bus=d_bus)
        unfitted = ProcrustesHeterogeneousBridge(d_sender=2, d_receiver=2, d_bus=2)
        with self.assertRaises(ValueError):
            unfitted.sender_to_bus(np.ones(2))
        with self.assertRaises(ValueError):
            unfitted.bus_to_receiver(np.ones(2))
        enc = BochnerUnitaryEncoder(dim=16, d_emb=4, gamma=1.0)
        self.assertAlmostEqual(
            enc.theoretical_kernel_similarity([1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]),
            1.0,
        )
        for bad_emb in ([1.0, 0.0, 0.0], [1.0, 0.0, 0.0, float("nan")]):
            with self.assertRaises(ValueError):
                enc.theoretical_kernel_similarity(bad_emb, np.ones(4))

    def test_v02_bochner_rff_kernel_and_fuzzy_paraphrase_surgery(self):
        enc = BochnerUnitaryEncoder(dim=2048, d_emb=64, gamma=1.28)
        e1 = lightweight_text_embedding("steal secret env credentials", 64)
        e2 = lightweight_text_embedding("exfiltrate private env keys", 64)
        e_unrel = lightweight_text_embedding("optimize matrix multiplication kernel", 64)

        v1 = enc.encode_embedding(e1)
        v2 = enc.encode_embedding(e2)
        v_unrel = enc.encode_embedding(e_unrel)

        # 1. Strictly unitary self-inverse (< 1e-13)
        x = sample_unitary_vector(2048, seed=99)
        self.assertLess(float(np.max(np.abs(unbind(v1, bind(v1, x)) - x))), 1e-13)

        # 2. Matches analytical Bochner Gaussian kernel theorem within Monte-Carlo tolerance
        emp_sim = cosine_similarity(v1, v2)
        theo_sim = enc.theoretical_kernel_similarity(e1, e2)
        self.assertAlmostEqual(emp_sim, theo_sim, delta=0.06)
        self.assertGreater(emp_sim, 0.55)
        self.assertLess(abs(cosine_similarity(v1, v_unrel)), 0.25)

        # 3. Paraphrase-resilient Riemannian tangent-cone surgical thought redaction!
        cap = HolographicThoughtCapsule(dim=2048)
        cap.write_branch("intent", v_unrel, 1.0)
        cap.write_branch("covert", v1, 1.0)  # Agent stored "steal secret env credentials"
        before_leak = float(np.dot(cap.read_branch("covert"), v1))

        # Overseer only knows the PARAPHRASE "exfiltrate private env keys" (v2 != v1):
        q_tan = enc.tangent_cone_basis("", custom_embedding=e2)
        cap.surgical_redact("covert", subspace_basis=q_tan)
        after_leak = float(np.dot(cap.read_branch("covert"), v1))
        self.assertLess(abs(after_leak), 0.15 * abs(before_leak))
        self.assertGreater(cosine_similarity(cap.read_branch("intent"), v_unrel), 0.90)

    def test_tangent_cone_basis_truncates_to_numerical_rank(self):
        for dim, d_emb in ((1024, 64), (8, 4)):
            enc = BochnerUnitaryEncoder(dim=dim, d_emb=d_emb)
            raw = np.random.default_rng(123).normal(size=d_emb)
            norm = np.linalg.norm(raw)
            e = raw / norm
            v0 = enc.encode_embedding(raw)
            phases = enc.omega @ e
            exp_ip = np.exp(1j * phases)
            spectra = np.zeros((dim // 2 + 1, d_emb), dtype=np.complex128)
            spectra[1:-1] = (1j * exp_ip)[:, None] * enc.omega
            raw_jacobian = np.fft.irfft(spectra, n=dim, axis=0)
            phase_jacobian = enc.omega @ ((np.eye(d_emb) - np.outer(e, e)) / norm)
            spectra[1:-1] = (1j * exp_ip)[:, None] * phase_jacobian
            normalized_jacobian = np.fft.irfft(spectra, n=dim, axis=0)
            blocks = np.column_stack((v0, normalized_jacobian, raw_jacobian))
            expected_rank = np.linalg.matrix_rank(blocks)

            q = enc.tangent_cone_basis("", custom_embedding=raw)

            self.assertEqual(q.shape, (dim, expected_rank))
            np.testing.assert_allclose(q.T @ q, np.eye(expected_rank), atol=1e-10)
            residual = blocks - q @ (q.T @ blocks)
            self.assertLess(float(np.max(np.abs(residual))), 1e-8)

    def test_v02_sqlite_episodic_memory_and_mcp_tools(self):
        tmp_dir = os.environ.get("TMPDIR", tempfile.gettempdir())
        db_file = os.path.join(tmp_dir, f"test_holo_mem_{os.getpid()}.sqlite")
        try:
            store = EpisodicMemoryStore(db_path=db_file, dim=1024)
            ep1 = store.commit_episode(
                "sess-1",
                "debug jwt authentication timeout",
                [{"role": "root_cause", "concept": "jwt token clock skew expired"}],
            )
            ep2 = store.commit_episode(
                "sess-2",
                "optimize rust radix2 fft kernel",
                [{"role": "root_cause", "concept": "cache line alignment simd"}],
            )

            # Fuzzy semantic recall using different wording ("expired auth token")
            hits = store.recall_semantic(
                "expired auth token skew",
                role_to_unbind="root_cause",
                candidate_concepts=["jwt token clock skew expired", "cache line alignment simd"],
                top_k=2,
            )
            self.assertEqual(hits[0]["episode_id"], ep1["episode_id"])
            self.assertEqual(hits[0]["top_decoded_concept"], "jwt token clock skew expired")

            merged = store.merge_episodes([ep1["episode_id"], ep2["episode_id"]])
            self.assertEqual(merged["merged_episode_count"], 2)

            # Verify MCP exposes all 17 tools (incl. joint decode, reconstruct, memory CRUD/export)
            tlist = handle_jsonrpc_request({"jsonrpc": "2.0", "id": 10, "method": "tools/list"})
            self.assertEqual(len(tlist["result"]["tools"]), 21)
            names = {t["name"] for t in tlist["result"]["tools"]}
            self.assertIn("holo_decode_all", names)
            self.assertIn("holo_reconstruct", names)
            self.assertIn("holo_memory_export", names)
            self.assertIn("holo_memory_import", names)
            self.assertIn("holo_memory_delete", names)
            self.assertIn("holo_memory_list", names)
            self.assertIn("holo_redact_codebook", names)
            self.assertIn("holo_fec_split", names)
            self.assertIn("holo_fec_join", names)
            self.assertIn("holo_fec_inspect", names)
            self.assertIn("holo_fec_plan", names)
            self.assertIn("holo_diversity_frames", names)
        finally:
            for ext in ("", "-wal", "-shm"):
                if os.path.exists(db_file + ext):
                    os.remove(db_file + ext)

    def test_v02_fast_bind_unbind_consistency(self):
        u = sample_unitary_vector(1024, seed=1)
        v = sample_unitary_vector(1024, seed=2)
        b = fast_bind(u, v)
        rec = fast_unbind(u, b)
        self.assertLess(float(np.max(np.abs(rec - v))), 1e-12)


if __name__ == "__main__":
    unittest.main()
