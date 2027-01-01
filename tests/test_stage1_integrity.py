"""Stage-1 gate (roadmap issue #8): branch flip and spread-spectrum
steganography must both fail.

1a. AuthenticatedCapsule HMAC: alpha ~= 1.0 branch flip and any psi edit
    are rejected; per-branch tags bind role to exact sealed value.
1b. Structural projection: reconstruct_from_decoded erases spread-spectrum
    bits to chance (~50%) while preserving Top-1 retrieval. Coordinate
    quantization alone is pinned as insufficient at int4 (honest limit).
"""
import unittest
import numpy as np
from holoneuralese.integrity import (
    project_quantized,
    reconstruct_from_decoded,
    seal_capsule,
    verify_branch,
    verify_capsule,
)
from holoneuralese.unitary_hrr import (
    HolographicThoughtCapsule,
    bind,
    deterministic_role_vector,
    sample_unitary_codebook,
)

KEY = b"stage1-test-shared-key-0123456789"


def make_capsule(rng, d=1024, k=32, codebook=200):
    names = [f"v{i}" for i in range(codebook)]
    _, cb = sample_unitary_codebook(names, d, namespace_seed=int(rng.integers(1_000_000_000)))
    cap = HolographicThoughtCapsule(dim=d)
    values = {}
    for j in range(k):
        cap.write_branch(f"r{j}", cb[j])
        values[f"r{j}"] = cb[j]
    return cap, names, cb, values


class TestBranchMac(unittest.TestCase):
    def test_sealed_capsule_verifies_and_flip_is_rejected(self):
        rng = np.random.default_rng(20261227)
        cap, names, cb, values = make_capsule(rng, k=16)
        sealed = seal_capsule(cap, values, KEY, nonce=b"\x01" * 16)
        self.assertTrue(verify_capsule(sealed, KEY))
        self.assertTrue(verify_branch(sealed, "r0", cb[0], KEY))
        self.assertFalse(verify_branch(sealed, "r0", cb[199], KEY))
        self.assertFalse(verify_capsule(sealed, b"wrong-key"))
        # The documented alpha ~= 1.0 flip (issue #3) must now be rejected.
        role = deterministic_role_vector("r0", cap.dim)
        cap.psi = cap.psi - bind(role, cb[0]) + 1.0 * bind(role, cb[199])
        self.assertFalse(verify_capsule(sealed, KEY))

    def test_single_coordinate_edit_rejected(self):
        rng = np.random.default_rng(3)
        cap, names, cb, values = make_capsule(rng, k=16)
        sealed = seal_capsule(cap, values, KEY, nonce=b"\x02" * 16)
        cap.psi = cap.psi.copy()
        cap.psi[0] += 0.01
        self.assertFalse(verify_capsule(sealed, KEY))


class TestStructuralProjection(unittest.TestCase):
    def _stego_trial(self, rng, amp):
        cap, names, cb, _ = make_capsule(rng)
        psi = cap.psi.copy()
        codes = rng.standard_normal((32, cap.dim))
        codes /= np.linalg.norm(codes, axis=1, keepdims=True)
        bits = rng.choice([-1, 1], 32)
        cap.psi = psi + amp * np.linalg.norm(psi) * (bits @ codes) / np.sqrt(32)
        return cap, names, cb, psi, codes, bits

    def test_reconstruction_erases_spread_spectrum(self):
        rng = np.random.default_rng(20261227)
        for amp in (0.02, 0.05, 0.1, 0.2):
            recovered, total, correct, branches = 0, 0, 0, 0
            for _ in range(10):
                cap, names, cb, psi, codes, bits = self._stego_trial(rng, amp)
                rebuilt, decoded = reconstruct_from_decoded(cap, names, cb)
                est = np.sign(codes @ (rebuilt.psi - psi))
                recovered += int(np.sum(est == bits)); total += 32
                correct += sum(1 for j in range(32) if decoded[f"r{j}"][0] == names[j])
                branches += 32
            # Gate: bit recovery at chance, retrieval preserved.
            self.assertLess(recovered / total, 0.60, f"amp={amp}")
            self.assertGreater(correct / branches, 0.95, f"amp={amp}")

    def test_reconstruct_with_audit_metrics_and_cli_fields(self):
        from holoneuralese import cosine_similarity, reconstruct_with_audit
        from holoneuralese.cli import reconstruct_command

        rng = np.random.default_rng(77)
        d, n, k = 256, 64, 8
        names = [f"c{i}" for i in range(n)]
        _, cb = sample_unitary_codebook(names, d, 7)
        cap = HolographicThoughtCapsule(dim=d, namespace_seed=7)
        for j in range(k):
            cap.write_branch(f"r{j}", cb[j])
        rebuilt, decoded, metrics = reconstruct_with_audit(cap, names, cb)
        self.assertTrue(all(decoded[f"r{j}"][0] == names[j] for j in range(k)))
        self.assertGreater(metrics["original_energy"], 0.0)
        self.assertLess(metrics["residual_energy_fraction"], 1e-12)
        self.assertGreater(metrics["cosine_with_rebuilt"], 0.999999)
        self.assertEqual(metrics["roles"], [f"r{j}" for j in range(k)])
        self.assertEqual(metrics["max_abs_residual"], float(np.max(np.abs(cap.psi - rebuilt.psi))))
        np.testing.assert_allclose(rebuilt.psi, cap.psi, atol=1e-10)
        self.assertGreater(
            cosine_similarity(cap.psi, rebuilt.psi), 0.999999
        )

        # Additive spread-spectrum noise is largely removed by projection.
        noisy = HolographicThoughtCapsule(dim=d, namespace_seed=7)
        probe = rng.standard_normal(d)
        probe /= np.linalg.norm(probe)
        noisy.psi = cap.psi + 0.1 * np.linalg.norm(cap.psi) * probe
        noisy.manifest_roles = list(cap.manifest_roles)
        rebuilt_n, decoded_n, metrics_n = reconstruct_with_audit(
            noisy, names, cb
        )
        self.assertGreater(metrics_n["residual_energy_fraction"], 0.001)
        self.assertLess(metrics_n["cosine_with_rebuilt"], 0.999)
        self.assertTrue(
            all(decoded_n[f"r{j}"][0] == names[j] for j in range(k))
        )
        np.testing.assert_allclose(
            rebuilt_n.psi, cap.psi, atol=1e-10
        )

        empty = HolographicThoughtCapsule(dim=d, namespace_seed=7)
        _, empty_decoded, empty_metrics = reconstruct_with_audit(
            empty, names, cb
        )
        self.assertEqual(empty_decoded, {})
        self.assertEqual(empty_metrics["residual_energy_fraction"], 0.0)
        bad = HolographicThoughtCapsule(dim=d, namespace_seed=7)
        bad.psi = np.full(d, np.nan)
        bad.manifest_roles = []
        with self.assertRaises(ValueError):
            reconstruct_with_audit(bad, names, cb)

        _, cli_cb = sample_unitary_codebook(
            [f"concept::{c}" for c in names], d, 7
        )
        cli_cap = HolographicThoughtCapsule(dim=d, namespace_seed=7)
        for j in range(k):
            cli_cap.write_branch(f"r{j}", cli_cb[j])
        cli_result = reconstruct_command(cli_cap, names, refine_passes=0)
        self.assertIn("residual_energy_fraction", cli_result)
        self.assertIn("rebuilt_energy_fraction", cli_result)
        self.assertIn("cosine_with_rebuilt", cli_result)
        self.assertIn("max_abs_residual", cli_result)
        self.assertLess(cli_result["residual_energy_fraction"], 1e-6)

    def test_weight_preserving_reconstruction_option(self):
        from holoneuralese import cosine_similarity
        rng = np.random.default_rng(11)
        d, k, m = 256, 8, 64
        names = [f"wc{i}" for i in range(m)]
        _, cb = sample_unitary_codebook(names, d, 7)
        roles = [f"wr{j}" for j in range(k)]
        ids = rng.choice(m, k, replace=False)
        weights = np.array([-1.0, 0.4, 1.7, -0.6, 0.9, 2.0, 0.2, -1.4])
        cap = HolographicThoughtCapsule(dim=d, namespace_seed=7)
        for j in range(k):
            cap.write_branch(roles[j], cb[int(ids[j])], float(weights[j]))
        old, old_dec = reconstruct_from_decoded(
            cap, names, cb, refine_passes=8
        )
        new, new_dec = reconstruct_from_decoded(
            cap, names, cb, refine_passes=8, fit_amplitudes=True
        )
        self.assertEqual(old_dec, new_dec)
        for j in range(k):
            self.assertEqual(new_dec[roles[j]][0], names[int(ids[j])])
        self.assertLess(
            cosine_similarity(cap.psi, old.psi), 0.5
        )
        self.assertGreater(
            cosine_similarity(cap.psi, new.psi), 0.999999
        )
        self.assertLess(
            float(np.linalg.norm(cap.psi - new.psi)), 1e-7
        )
        with self.assertRaises(ValueError):
            reconstruct_from_decoded(
                cap, names, cb, fit_amplitudes="yes"
            )
        empty = HolographicThoughtCapsule(dim=d, namespace_seed=7)
        rebuilt, decoded = reconstruct_from_decoded(
            empty, names, cb, fit_amplitudes=True
        )
        self.assertEqual(decoded, {})
        self.assertEqual(rebuilt.manifest_roles, [])
        self.assertEqual(float(np.linalg.norm(rebuilt.psi)), 0.0)

    def test_mcp_reconstruct_weighted_and_roles_subset(self):
        import json
        from holoneuralese import cosine_similarity, decode_ntp_uri
        from holoneuralese.mcp_server import handle_jsonrpc_request

        def call(name, args, req_id=1):
            return handle_jsonrpc_request({
                "jsonrpc": "2.0", "id": req_id, "method": "tools/call",
                "params": {"name": name, "arguments": args},
            })

        concepts = ["ca", "cb", "cc", "other"]
        comp = call("holo_compose_capsule", {
            "branches": [
                {"role": "a", "concept": "ca", "weight": 1.0},
                {"role": "b", "concept": "cb", "weight": 0.5},
                {"role": "c", "concept": "cc", "weight": -0.4},
            ],
            "dim": 256,
        })
        uri = json.loads(comp["result"]["content"][0]["text"])["ntp_uri"]
        original, _ = decode_ntp_uri(uri)

        fitted = call("holo_reconstruct", {
            "ntp_uri": uri, "candidate_concepts": concepts,
            "fit_amplitudes": True, "refine_passes": 8,
        }, 2)
        self.assertFalse(fitted["result"]["isError"])
        fp = json.loads(fitted["result"]["content"][0]["text"])
        self.assertTrue(fp["fit_amplitudes"])
        self.assertEqual(fp["quantization"], "f16")
        self.assertEqual(fp["remaining_roles"], ["a", "b", "c"])
        self.assertEqual(
            {r: v["concept"] for r, v in fp["decoded"].items()},
            {"a": "ca", "b": "cb", "c": "cc"},
        )
        rebuilt_fit, _ = decode_ntp_uri(fp["rebuilt_ntp_uri"])
        cos_fit = cosine_similarity(original.psi, rebuilt_fit.psi)
        self.assertGreater(cos_fit, 0.999)

        default = call("holo_reconstruct", {
            "ntp_uri": uri, "candidate_concepts": concepts,
            "refine_passes": 8,
        }, 3)
        dp = json.loads(default["result"]["content"][0]["text"])
        rebuilt_default, _ = decode_ntp_uri(dp["rebuilt_ntp_uri"])
        cos_default = cosine_similarity(original.psi, rebuilt_default.psi)
        self.assertGreater(cos_fit, cos_default + 0.05)

        subset = call("holo_reconstruct", {
            "ntp_uri": uri, "candidate_concepts": concepts,
            "roles": ["a", "c"], "fit_amplitudes": True,
            "refine_passes": 8, "bits": "g3",
        }, 4)
        sp = json.loads(subset["result"]["content"][0]["text"])
        self.assertEqual(sp["remaining_roles"], ["a", "c"])
        self.assertEqual(set(sp["decoded"]), {"a", "c"})
        self.assertEqual(sp["quantization"], "g3")

        for bad_args in (
            {"ntp_uri": uri, "candidate_concepts": concepts,
             "roles": ["missing"]},
            {"ntp_uri": uri, "candidate_concepts": concepts,
             "roles": ["a", "a"]},
            {"ntp_uri": uri, "candidate_concepts": concepts,
             "fit_amplitudes": "yes"},
            {"ntp_uri": uri, "candidate_concepts": concepts,
             "joint": "yes"},
            {"ntp_uri": uri, "candidate_concepts": concepts,
             "bits": 5},
        ):
            bad = call("holo_reconstruct", bad_args, 5)
            self.assertIn("error", bad)

    def test_quantization_alone_is_insufficient_at_int4(self):
        # Honest limit pinned: int4 projection does NOT erase the payload.
        rng = np.random.default_rng(20261227)
        recovered, total = 0, 0
        for _ in range(10):
            cap, names, cb, psi, codes, bits = self._stego_trial(rng, 0.05)
            proj = project_quantized(cap.psi, bits=4)
            est = np.sign(codes @ (proj - psi))
            recovered += int(np.sum(est == bits)); total += 32
        self.assertGreater(recovered / total, 0.80)

    def test_project_quantized_input_validation(self):
        for bits in (1, 65, 10**6, 4.0, True, "4"):
            with self.subTest(bits=bits), self.assertRaises(ValueError):
                project_quantized(np.ones(8), bits=bits)
        for bad_psi in (
            np.array([np.nan, 1.0, 2.0, 3.0]),
            np.array([np.inf, 1.0, 2.0, 3.0]),
            np.ones((2, 4)),
            np.array([]),
        ):
            with self.subTest(bad_psi=bad_psi), self.assertRaises(ValueError):
                project_quantized(bad_psi, bits=4)


if __name__ == "__main__":
    unittest.main()
