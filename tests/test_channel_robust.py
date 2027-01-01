import unittest

import numpy as np

from holoneuralese import (
    HolographicThoughtCapsule,
    bind,
    combine_diverse_capsules,
    decode_capsule_diverse,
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
        from holoneuralese.channel_robust import validate_energy_fallback_margin

        for vector in (np.zeros((2, 2)), np.array([0.0, np.nan, 0.0, 1.0])):
            with self.assertRaises(ValueError):
                winsorize_channel_impulses(vector)
        for bad in (0, -1, True, "4", float("nan"), float("inf"), 10**400):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                winsorize_channel_impulses(np.ones(8), bad)
        for bad in (-0.1, 1.1, True, "0.1", float("nan"), float("inf"), 10**400):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_energy_fallback_margin(bad)
        cap = HolographicThoughtCapsule(dim=8)
        cap.psi = np.ones(8)
        for bad in (0, -1, True, "8", float("nan"), float("inf"), 10**400):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                combine_diverse_capsules(
                    [cap], method="auto", auto_gap_factor=bad
                )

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

    def test_diverse_combine_mean_median_and_validation(self):
        d, seed = 256, 7
        rng = np.random.default_rng(seed)
        base = HolographicThoughtCapsule(dim=d, namespace_seed=seed)
        base.psi = rng.normal(size=d)
        base.manifest_roles = ["r0", "r1"]
        plus = HolographicThoughtCapsule(dim=d, namespace_seed=seed)
        plus.psi = base.psi + 0.5
        plus.manifest_roles = list(base.manifest_roles)
        minus = HolographicThoughtCapsule(dim=d, namespace_seed=seed)
        minus.psi = base.psi - 0.5
        minus.manifest_roles = list(base.manifest_roles)
        corrupted = HolographicThoughtCapsule(dim=d, namespace_seed=seed)
        corrupted.psi = base.psi.copy()
        corrupted.psi[:8] += 1000.0
        corrupted.manifest_roles = list(base.manifest_roles)

        mean = combine_diverse_capsules([base, plus, minus], method="mean")
        np.testing.assert_allclose(mean.psi, base.psi, atol=1e-12)
        self.assertEqual(mean.dim, d)
        self.assertEqual(mean.namespace_seed, seed)
        self.assertEqual(mean.manifest_roles, base.manifest_roles)
        median = combine_diverse_capsules(
            [base, base, corrupted], method="median"
        )
        np.testing.assert_allclose(median.psi, base.psi, atol=0.0)
        # Per-copy winsorization happens before combining.
        clipped = combine_diverse_capsules(
            [base, corrupted], method="mean", winsorize_each_sigma=4.0
        )
        manual = (
            winsorize_channel_impulses(base.psi, 4.0)
            + winsorize_channel_impulses(corrupted.psi, 4.0)
        ) / 2.0
        np.testing.assert_allclose(clipped.psi, manual, atol=1e-12)
        # Inputs are not mutated.
        self.assertAlmostEqual(float(corrupted.psi[0] - base.psi[0]), 1000.0)

        with self.assertRaises(ValueError):
            combine_diverse_capsules([])
        with self.assertRaises(ValueError):
            combine_diverse_capsules([base], method="max")
        with self.assertRaises(ValueError):
            combine_diverse_capsules([base, object()])
        wrong_dim = HolographicThoughtCapsule(dim=128, namespace_seed=seed)
        wrong_dim.psi = np.zeros(128)
        wrong_dim.manifest_roles = list(base.manifest_roles)
        with self.assertRaises(ValueError):
            combine_diverse_capsules([base, wrong_dim])
        wrong_seed = HolographicThoughtCapsule(dim=d, namespace_seed=seed + 1)
        wrong_seed.psi = base.psi.copy()
        wrong_seed.manifest_roles = list(base.manifest_roles)
        with self.assertRaises(ValueError):
            combine_diverse_capsules([base, wrong_seed])
        wrong_roles = HolographicThoughtCapsule(dim=d, namespace_seed=seed)
        wrong_roles.psi = base.psi.copy()
        wrong_roles.manifest_roles = ["r0"]
        with self.assertRaises(ValueError):
            combine_diverse_capsules([base, wrong_roles])
        with self.assertRaises(ValueError):
            combine_diverse_capsules([base], winsorize_each_sigma=0)

    def test_decode_capsule_diverse_median_rejects_corrupted_copy(self):
        import math
        from holoneuralese.unitary_hrr import deterministic_role_vector

        d, n, k, seed = 512, 64, 8, 7
        names = [f"c{i}" for i in range(n)]
        _, cb = sample_unitary_codebook(names, d, seed)
        roles = [f"r{i}" for i in range(k)]
        rng = np.random.default_rng(seed)
        ids = rng.choice(n, k, replace=False)
        clean = HolographicThoughtCapsule(dim=d, namespace_seed=seed)
        for j in range(k):
            clean.write_branch(roles[j], cb[int(ids[j])])
        bad = HolographicThoughtCapsule(dim=d, namespace_seed=seed)
        bad.psi = clean.psi.copy()
        bad.psi[:128] += 50.0 * (np.linalg.norm(clean.psi) / math.sqrt(d))
        bad.manifest_roles = list(clean.manifest_roles)
        out = decode_capsule_diverse(
            [clean, clean, bad], names, cb, roles,
            method="median", winsorize_each_sigma=None, refine_passes=8,
        )
        for j in range(k):
            self.assertEqual(out[roles[j]][0], names[int(ids[j])])
        checked = decode_capsule_diverse(
            [clean, clean, bad], names, cb, roles,
            method="median", winsorize_each_sigma=None, refine_passes=8,
            min_cosine=0.5,
        )
        for j in range(k):
            self.assertEqual(checked[roles[j]]["concept"], names[int(ids[j])])
            self.assertTrue(checked[roles[j]]["accepted"])
        fallback = decode_capsule_diverse(
            [clean, clean, bad], names, cb, roles,
            method="median", winsorize_each_sigma=None, refine_passes=8,
            energy_fallback_margin=0.1,
        )
        self.assertIsInstance(fallback, dict)
        with self.assertRaises(ValueError):
            decode_capsule_diverse(
                [clean], names, cb, roles, energy_fallback_margin=1.1
            )

    def test_auto_combine_selects_median_only_at_outlier_coordinates(self):
        import io
        import json
        from contextlib import redirect_stdout
        from holoneuralese import encode_ntp_uri
        from holoneuralese.cli import main as cli_main
        from holoneuralese.mcp_server import handle_jsonrpc_request

        d, seed = 32, 9
        base = HolographicThoughtCapsule(dim=d, namespace_seed=seed)
        base.psi = np.zeros(d)
        base.manifest_roles = ["r0"]
        c1 = HolographicThoughtCapsule(dim=d, namespace_seed=seed)
        c1.psi = base.psi - 1.0
        c1.manifest_roles = ["r0"]
        c2 = HolographicThoughtCapsule(dim=d, namespace_seed=seed)
        c2.psi = base.psi.copy()
        c2.manifest_roles = ["r0"]
        c3 = HolographicThoughtCapsule(dim=d, namespace_seed=seed)
        c3.psi = base.psi + 1.0
        c3.psi[0] = 100.0
        c3.manifest_roles = ["r0"]

        mean = combine_diverse_capsules([c1, c2, c3], method="mean")
        self.assertAlmostEqual(float(mean.psi[0]), (100.0 - 1.0 + 0.0) / 3.0)
        auto = combine_diverse_capsules([c1, c2, c3], method="auto")
        np.testing.assert_allclose(auto.psi, base.psi, atol=1e-12)
        # Large gap factor disables median gating and falls back to mean.
        high = combine_diverse_capsules(
            [c1, c2, c3], method="auto", auto_gap_factor=200.0
        )
        np.testing.assert_allclose(high.psi, mean.psi, atol=1e-12)
        # Two copies: mean and auto coincide (median==mean for 2 copies).
        np.testing.assert_allclose(
            combine_diverse_capsules([c1, c3], method="auto").psi,
            combine_diverse_capsules([c1, c3], method="mean").psi,
            atol=1e-12,
        )
        for bad in (0, -1, True, "8", float("nan"), float("inf")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                combine_diverse_capsules(
                    [c1, c2, c3], method="auto", auto_gap_factor=bad
                )

        # CLI decode-all accepts diversity method auto + gap factor.
        u1 = encode_ntp_uri(c1, quantize_fp16=True)
        u2 = encode_ntp_uri(c2, quantize_fp16=True)
        u3 = encode_ntp_uri(c3, quantize_fp16=True)
        buf = io.StringIO()
        with redirect_stdout(buf):
            cli_main([
                "decode-all", "--uri", u1, "--uri", u2, "--uri", u3,
                "--concepts", "c0,c1", "--diversity-method", "auto",
                "--auto-gap-factor", "8",
            ])
        out = json.loads(buf.getvalue())
        self.assertEqual(out["diversity_method"], "auto")
        self.assertEqual(out["auto_gap_factor"], 8.0)
        self.assertEqual(out["diversity_copies"], 3)

        # MCP holo_decode_all accepts auto and validates the factor.
        call = lambda args: handle_jsonrpc_request({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "holo_decode_all", "arguments": args},
        })
        resp = call({
            "ntp_uris": [u1, u2, u3], "candidate_concepts": ["c0", "c1"],
            "diversity_method": "auto", "auto_gap_factor": 8.0,
        })
        payload = json.loads(resp["result"]["content"][0]["text"])
        self.assertEqual(payload["diversity_method"], "auto")
        self.assertEqual(payload["auto_gap_factor"], 8.0)
        for bad in (0, -1, True, "8"):
            bad_resp = call({
                "ntp_uris": [u1, u2, u3],
                "candidate_concepts": ["c0", "c1"],
                "diversity_method": "auto", "auto_gap_factor": bad,
            })
            self.assertIn("error", bad_resp)
        # auto_gap_factor rejected on single-URI path.
        single_resp = call({
            "ntp_uri": u1, "candidate_concepts": ["c0", "c1"],
            "auto_gap_factor": 8.0,
        })
        self.assertIn("error", single_resp)

    def test_polarity_mean_balances_common_mode_and_auto_rejects_mixed(self):
        import io
        import json
        from contextlib import redirect_stderr, redirect_stdout
        from holoneuralese import (
            encode_diversity_frames,
            encode_ntp_uri,
            ntp_bytes_to_uri,
        )
        from holoneuralese.cli import main as cli_main
        from holoneuralese.mcp_server import handle_jsonrpc_request

        d, seed = 32, 9
        common = np.linspace(1.0, 2.0, d)
        base = HolographicThoughtCapsule(dim=d, namespace_seed=seed)
        base.psi = np.zeros(d)
        base.manifest_roles = ["r"]
        caps = []
        for sign in (1, -1, 1):
            cap = HolographicThoughtCapsule(dim=d, namespace_seed=seed)
            cap.psi = base.psi + sign * common
            cap.manifest_roles = ["r"]
            caps.append(cap)
        mean = combine_diverse_capsules(caps, method="mean")
        np.testing.assert_allclose(mean.psi, common / 3.0, atol=1e-12)
        balanced = combine_diverse_capsules(
            caps, method="polarity_mean", polarities=[1, -1, 1]
        )
        np.testing.assert_allclose(balanced.psi, base.psi, atol=1e-12)
        two = combine_diverse_capsules(
            caps[:2], method="polarity_mean", polarities=[1, -1]
        )
        np.testing.assert_allclose(two.psi, base.psi, atol=1e-12)
        same = combine_diverse_capsules(
            caps, method="polarity_mean", polarities=[1, 1, 1]
        )
        np.testing.assert_allclose(same.psi, mean.psi, atol=1e-12)
        with self.assertRaises(ValueError):
            combine_diverse_capsules(caps, method="polarity_mean")
        with self.assertRaises(ValueError):
            combine_diverse_capsules(
                caps, method="polarity_mean", polarities=[1, -1]
            )
        with self.assertRaises(ValueError):
            combine_diverse_capsules(
                caps, method="polarity_mean", polarities=[1, 0, 1]
            )
        with self.assertRaises(ValueError):
            combine_diverse_capsules(
                caps, method="polarity_mean", polarities=[1, True, 1]
            )
        with self.assertRaises(ValueError):
            combine_diverse_capsules(
                caps, method="auto", polarities=[1, -1, 1]
            )
        combine_diverse_capsules(
            caps, method="auto", polarities=[1, 1, 1]
        )

        # CLI / MCP preserve pol metadata and expose polarity_mean; auto on
        # mixed-polarity URIs fails closed.
        _, cb = sample_unitary_codebook(
            [f"concept::{c}" for c in ("alpha", "beta", "gamma")], d, seed
        )
        cap = HolographicThoughtCapsule(dim=d, namespace_seed=seed)
        cap.write_branch("goal", cb[0])
        cap.write_branch("risk", cb[1])
        frames = encode_diversity_frames(
            cap, copies=3, bits="g3", compress=True,
            alternate_polarity=True,
        )
        uris = [ntp_bytes_to_uri(frame) for frame in frames]
        buf = io.StringIO()
        with redirect_stdout(buf):
            cli_main([
                "decode-all", "--uri", uris[0], "--uri", uris[1],
                "--uri", uris[2], "--concepts", "alpha,beta,gamma",
                "--diversity-method", "polarity_mean",
            ])
        cli_out = json.loads(buf.getvalue())
        self.assertEqual(cli_out["diversity_method"], "polarity_mean")
        self.assertEqual(cli_out["diversity_polarities"], [1, -1, 1])
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cli_main([
                "decode-all", "--uri", uris[0], "--uri", uris[1],
                "--uri", uris[2], "--concepts", "alpha,beta,gamma",
                "--diversity-method", "auto",
            ])
        resp = handle_jsonrpc_request({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "holo_decode_all", "arguments": {
                "ntp_uris": uris,
                "candidate_concepts": ["alpha", "beta", "gamma"],
                "diversity_method": "polarity_mean",
            }},
        })
        payload = json.loads(resp["result"]["content"][0]["text"])
        self.assertEqual(payload["diversity_method"], "polarity_mean")
        self.assertEqual(payload["diversity_polarities"], [1, -1, 1])
        bad_resp = handle_jsonrpc_request({
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": "holo_decode_all", "arguments": {
                "ntp_uris": uris,
                "candidate_concepts": ["alpha", "beta", "gamma"],
                "diversity_method": "auto",
            }},
        })
        self.assertIn("error", bad_resp)

    def test_mcp_decode_all_diversity_ntp_uris(self):
        import json
        from holoneuralese import encode_ntp_uri
        from holoneuralese.mcp_server import handle_jsonrpc_request

        def call(name, args, req_id=1):
            return handle_jsonrpc_request({
                "jsonrpc": "2.0", "id": req_id, "method": "tools/call",
                "params": {"name": name, "arguments": args},
            })

        d, seed = 256, 7
        concepts = [f"c{i}" for i in range(8)]
        _, cb = sample_unitary_codebook(
            [f"concept::{c}" for c in concepts], d, seed
        )
        roles = [f"r{j}" for j in range(6)]
        rng = np.random.default_rng(seed)
        ids = rng.choice(len(concepts), len(roles), replace=False)
        clean = HolographicThoughtCapsule(dim=d, namespace_seed=seed)
        for j, role in enumerate(roles):
            clean.write_branch(role, cb[int(ids[j])])
        bad = HolographicThoughtCapsule(dim=d, namespace_seed=seed)
        bad.psi = clean.psi.copy()
        bad.psi[:64] += 100.0 * (
            np.linalg.norm(clean.psi) / np.sqrt(d)
        )
        bad.manifest_roles = list(clean.manifest_roles)
        uris = [
            encode_ntp_uri(clean, quantize_fp16=True),
            encode_ntp_uri(clean, quantize_fp16=True),
            encode_ntp_uri(bad, quantize_fp16=True),
        ]
        resp = call("holo_decode_all", {
            "ntp_uris": uris, "diversity_method": "median",
            "winsorize_each_sigma": 4.0,
            "candidate_concepts": concepts, "refine_passes": 8,
        }, 2)
        self.assertFalse(resp["result"]["isError"])
        payload = json.loads(resp["result"]["content"][0]["text"])
        self.assertEqual(payload["diversity_copies"], 3)
        self.assertEqual(payload["diversity_method"], "median")
        self.assertEqual(payload["winsorize_each_sigma"], 4.0)
        self.assertEqual(payload["roles"], roles)
        for j, role in enumerate(roles):
            self.assertEqual(
                payload["decoded"][role]["concept"],
                concepts[int(ids[j])],
            )
            self.assertTrue(payload["decoded"][role]["accepted"])
        for bad_args in (
            {"candidate_concepts": concepts},
            {"ntp_uri": uris[0], "ntp_uris": uris,
             "candidate_concepts": concepts},
            {"ntp_uris": [], "candidate_concepts": concepts},
            {"ntp_uris": uris, "diversity_method": "max",
             "candidate_concepts": concepts},
            {"ntp_uris": uris, "winsorize_each_sigma": 0,
             "candidate_concepts": concepts},
            {"ntp_uris": uris, "winsorize_sigma": 4.0,
             "candidate_concepts": concepts},
        ):
            bad_resp = call("holo_decode_all", bad_args, 3)
            self.assertIn("error", bad_resp)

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
