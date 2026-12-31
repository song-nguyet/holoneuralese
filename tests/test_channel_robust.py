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

    def test_energy_fallback_low_snr_vs_clean(self):
        d, n, k, seed = 1024, 128, 48, 20300102
        names = [f"space-concept-{i}" for i in range(n)]
        _, cb = sample_unitary_codebook(names, d, seed)
        roles = [f"space-role-{j}" for j in range(k)]
        rng = np.random.default_rng(seed)
        ids = rng.choice(n, k, replace=False)
        x = sum((bind(deterministic_role_vector(roles[j], d, seed), cb[ids[j]])
                 for j in range(k)), np.zeros(d))

        clean = HolographicThoughtCapsule(dim=d, namespace_seed=seed)
        clean.psi = x
        high = decode_capsule_robust(
            clean, names, cb, roles, sigma_limit=4.0, refine_passes=8,
            energy_fallback_margin=0.10,
        )
        joint = clean.decode_all_residual(roles, names, cb, refine_passes=8)
        self.assertEqual(high, joint)

        # AWGN -10 dB: winsorization is a no-op, energy is below the
        # noise-floor + margin gate, and the reliable fallback is single-role.
        noise = rng.normal(0.0, np.linalg.norm(x) / np.sqrt(d) * 10 ** 0.5, d)
        noisy = HolographicThoughtCapsule(dim=d, namespace_seed=seed)
        noisy.psi = x + noise
        adaptive = decode_capsule_robust(
            noisy, names, cb, roles, sigma_limit=4.0, refine_passes=8,
            energy_fallback_margin=0.10,
        )
        single = {
            role: noisy.decode_against_codebook(role, names, cb)[0]
            for role in roles
        }
        self.assertEqual(adaptive, single)
        report = noisy.decode_all_residual_report(
            roles, names, cb, min_cosine=0.0, refine_passes=8
        )
        joint_noisy = {
            role: (report["decoded"][role]["concept"],
                   report["decoded"][role]["cosine"])
            for role in roles
        }
        self.assertNotEqual(adaptive, joint_noisy)

        checked = decode_capsule_robust(
            noisy, names, cb, roles, sigma_limit=4.0, refine_passes=8,
            min_cosine=0.05, energy_fallback_margin=0.10,
        )
        for role in roles:
            name, cos = single[role]
            self.assertEqual(checked[role]["concept"], name)
            self.assertAlmostEqual(checked[role]["cosine"], cos, places=12)
            self.assertEqual(
                checked[role]["accepted"], bool(abs(cos) >= 5e-2)
            )
            self.assertIn("runner_up", checked[role])
            self.assertIn("runner_up_cosine", checked[role])

    def test_energy_fallback_validation_and_empty_roles(self):
        cap = HolographicThoughtCapsule(dim=16)
        for bad in (True, -0.1, 1.1, float("nan"), float("inf"), "0.1"):
            with self.assertRaises(ValueError):
                decode_capsule_robust(
                    cap, ["a"], np.eye(16)[:1], [], energy_fallback_margin=bad
                )
        out = decode_capsule_robust(
            cap, [], np.zeros((0, 16)), [], energy_fallback_margin=0.1
        )
        self.assertEqual(out, {})
        out_checked = decode_capsule_robust(
            cap, [], np.zeros((0, 16)), [], min_cosine=0.5,
            energy_fallback_margin=0.0,
        )
        self.assertEqual(out_checked, {})

    def test_cli_and_mcp_decode_all_expose_energy_fallback(self):
        import io
        import json
        from contextlib import redirect_stdout
        from holoneuralese.cli import decode_all_command, main as cli_main
        from holoneuralese.mcp_server import handle_jsonrpc_request
        from holoneuralese import encode_ntp_uri

        d = 256
        concepts = [f"c{i}" for i in range(4)]
        _, cb = sample_unitary_codebook(
            [f"concept::{c}" for c in concepts], d
        )
        roles = [f"r{j}" for j in range(8)]
        cap = HolographicThoughtCapsule(dim=d)
        cap.psi = np.random.default_rng(7).normal(size=d)
        cap.manifest_roles = list(roles)
        single = {
            role: cap.decode_against_codebook(role, concepts, cb)[0]
            for role in roles
        }
        prog = decode_all_command(
            cap, concepts, energy_fallback_margin=0.10
        )
        self.assertTrue(prog["used_single_role_fallback"])
        self.assertEqual(prog["energy_fallback_margin"], 0.10)
        for role in roles:
            self.assertEqual(
                (prog["decoded"][role]["concept"],
                 prog["decoded"][role]["cosine"]),
                single[role],
            )
        no_fallback = decode_all_command(cap, concepts)
        self.assertFalse(no_fallback["used_single_role_fallback"])
        self.assertIsNone(no_fallback["energy_fallback_margin"])

        uri = encode_ntp_uri(cap, quantize_fp16=True)
        from holoneuralese import decode_ntp_uri
        cap_uri, _ = decode_ntp_uri(uri)
        single_uri = {
            role: cap_uri.decode_against_codebook(role, concepts, cb)[0]
            for role in roles
        }
        buf = io.StringIO()
        with redirect_stdout(buf):
            cli_main([
                "decode-all", "--uri", uri, "--concepts", ",".join(concepts),
                "--energy-fallback-margin", "0.1",
            ])
        parsed = json.loads(buf.getvalue())
        self.assertTrue(parsed["used_single_role_fallback"])
        for role in roles:
            self.assertEqual(
                parsed["decoded"][role]["concept"],
                single_uri[role][0],
            )

        def call(name, args, req_id=1):
            return handle_jsonrpc_request({
                "jsonrpc": "2.0", "id": req_id, "method": "tools/call",
                "params": {"name": name, "arguments": args},
            })

        resp = call("holo_decode_all", {
            "ntp_uri": uri, "candidate_concepts": concepts,
            "energy_fallback_margin": 0.1,
        }, 2)
        self.assertFalse(resp["result"]["isError"])
        payload = json.loads(resp["result"]["content"][0]["text"])
        self.assertTrue(payload["used_single_role_fallback"])
        self.assertEqual(payload["energy_fallback_margin"], 0.1)
        for role in roles:
            self.assertEqual(
                (payload["decoded"][role]["concept"],
                 payload["decoded"][role]["cosine"]),
                single_uri[role],
            )
        normal = call("holo_decode_all", {
            "ntp_uri": uri, "candidate_concepts": concepts,
        }, 3)
        out = json.loads(normal["result"]["content"][0]["text"])
        self.assertFalse(out["used_single_role_fallback"])
        self.assertIsNone(out["energy_fallback_margin"])
        for bad in (1.1, -0.1, True, "0.1"):
            bad_resp = call("holo_decode_all", {
                "ntp_uri": uri, "candidate_concepts": concepts,
                "energy_fallback_margin": bad,
            }, 4)
            self.assertIn("error", bad_resp)
        with self.assertRaises(ValueError):
            decode_all_command(
                cap, concepts, energy_fallback_margin=1.1
            )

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
