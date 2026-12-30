"""Tests for the reusable JointCodebookDecoder and refactored spectral core."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import (
    HolographicThoughtCapsule,
    JointCodebookDecoder,
    sample_unitary_codebook,
)


class TestJointCodebookDecoder(unittest.TestCase):

    def _capsule(self, dim=256, k=12, m=48, seed=5, namespace_seed=2026,
                 weights=None):
        rng = np.random.default_rng(seed)
        names = [f"c{i}" for i in range(m)]
        _, cb = sample_unitary_codebook(names, dim, namespace_seed)
        roles = [f"r{i}" for i in range(k)]
        cap = HolographicThoughtCapsule(dim=dim, namespace_seed=namespace_seed)
        idx = rng.choice(m, k, replace=False)
        ws = weights if weights is not None else rng.uniform(0.4, 1.0, k)
        for i in range(k):
            cap.write_branch(roles[i], cb[idx[i]], float(ws[i]))
        return cap, names, cb, roles, idx

    def test_prepared_decoder_matches_capsule_all_modes(self):
        cap, names, cb, roles, idx = self._capsule(seed=9)
        dec = JointCodebookDecoder(
            names, cb, dim=cap.dim, namespace_seed=cap.namespace_seed
        )
        for refine_passes, restarts in ((0, 0), (8, 0), (8, 1)):
            top = dec.decode(
                cap.psi, roles, refine_passes=refine_passes, restarts=restarts
            )
            capsule_top = cap.decode_all_residual(
                roles, names, cb, refine_passes=refine_passes, restarts=restarts
            )
            checked = dec.decode_checked(
                cap.psi, roles, min_cosine=0.5,
                refine_passes=refine_passes, restarts=restarts,
            )
            capsule_checked = cap.decode_all_residual_checked(
                roles, names, cb, min_cosine=0.5,
                refine_passes=refine_passes, restarts=restarts,
            )
            ranked = dec.decode_ranked(
                cap.psi, roles, refine_passes=refine_passes, restarts=restarts
            )
            capsule_ranked = cap.decode_all_residual_ranked(
                roles, names, cb, refine_passes=refine_passes, restarts=restarts
            )
            self.assertEqual(set(top), set(roles))
            self.assertEqual(set(ranked), set(roles))
            for role in roles:
                self.assertEqual(top[role][0], capsule_top[role][0])
                self.assertAlmostEqual(top[role][1], capsule_top[role][1], places=10)
                for field in ("concept", "accepted", "runner_up"):
                    self.assertEqual(checked[role][field], capsule_checked[role][field])
                self.assertAlmostEqual(
                    checked[role]["cosine"], capsule_checked[role]["cosine"], places=10
                )
                if checked[role]["runner_up"] is not None:
                    self.assertAlmostEqual(
                        checked[role]["runner_up_cosine"],
                        capsule_checked[role]["runner_up_cosine"], places=10,
                    )
                self.assertEqual(
                    [name for name, _ in ranked[role]],
                    [name for name, _ in capsule_ranked[role]],
                )
                np.testing.assert_allclose(
                    [cos for _, cos in ranked[role]],
                    [cos for _, cos in capsule_ranked[role]],
                    atol=1e-9,
                )
                # The prepared decoder ranks the planted concept first.
                self.assertEqual(top[role][0], names[idx[roles.index(role)]])
            self.assertEqual(checked, dec.decode_checked(
                cap.psi, roles, min_cosine=0.5,
                refine_passes=refine_passes, restarts=restarts,
            ))

    def test_negative_weights_and_runner_up_consistency(self):
        weights = [-1.0, -0.5, 0.25, 1.0, 1.0, 1.0]
        cap, names, cb, roles, idx = self._capsule(
            dim=128, k=len(weights), m=32, seed=13, weights=weights
        )
        dec = JointCodebookDecoder(names, cb, dim=cap.dim,
                                   namespace_seed=cap.namespace_seed)
        top = dec.decode(cap.psi, roles)
        checked = dec.decode_checked(cap.psi, roles, min_cosine=0.0)
        ranked = dec.decode_ranked(cap.psi, roles)
        for i, role in enumerate(roles):
            self.assertEqual(top[role][0], names[idx[i]])
            if weights[i] < 0:
                self.assertLess(top[role][1], 0.0)
            else:
                self.assertGreater(top[role][1], 0.0)
            self.assertEqual(checked[role]["concept"], ranked[role][0][0])
            self.assertEqual(checked[role]["runner_up"], ranked[role][1][0])
            self.assertAlmostEqual(
                checked[role]["runner_up_cosine"], ranked[role][1][1], places=12
            )

    def test_rank_roles_subset_and_validation(self):
        cap, names, cb, roles, idx = self._capsule(dim=128, k=8, m=32, seed=41)
        dec = JointCodebookDecoder(names, cb, dim=cap.dim,
                                   namespace_seed=cap.namespace_seed)
        for refine_passes in (0, 8):
            full = cap.decode_all_residual_ranked(
                roles, names, cb, refine_passes=refine_passes
            )
            subset_names = [roles[5], roles[1], roles[3]]
            cap_subset = cap.decode_all_residual_ranked(
                roles, names, cb, refine_passes=refine_passes,
                rank_roles=subset_names,
            )
            dec_subset = dec.decode_ranked(
                cap.psi, roles, refine_passes=refine_passes,
                rank_roles=subset_names,
            )
            self.assertEqual(list(cap_subset), subset_names)
            self.assertEqual(list(dec_subset), subset_names)
            for role in subset_names:
                self.assertEqual(cap_subset[role], full[role])
                self.assertEqual(dec_subset[role], full[role])
            self.assertEqual(cap.decode_all_residual_ranked(
                roles, names, cb, refine_passes=refine_passes, rank_roles=[]), {})
            self.assertEqual(dec.decode_ranked(
                cap.psi, roles, refine_passes=refine_passes, rank_roles=[]), {})
            for bad_rank in ([roles[0], roles[0]], ["not-a-role"]):
                with self.assertRaises(ValueError):
                    cap.decode_all_residual_ranked(
                        roles, names, cb, refine_passes=refine_passes,
                        rank_roles=bad_rank,
                    )
                with self.assertRaises(ValueError):
                    dec.decode_ranked(
                        cap.psi, roles, refine_passes=refine_passes,
                        rank_roles=bad_rank,
                    )
        with self.assertRaises(ValueError):
            cap.decode_all_residual_ranked(
                [], names[:0], np.zeros((0, cap.dim)), rank_roles=["r"]
            )
        with self.assertRaises(ValueError):
            dec.decode_ranked(cap.psi, [], rank_roles=["r"])

    def test_codebook_is_copied_read_only_and_role_cache_is_bounded(self):
        cap, names, cb, roles, idx = self._capsule(dim=128, k=4, m=16, seed=21)
        dec = JointCodebookDecoder(
            names, cb, dim=cap.dim, namespace_seed=cap.namespace_seed,
            role_cache_size=2,
        )
        self.assertFalse(dec.codebook.flags.writeable)
        self.assertEqual(dec.names, tuple(names))
        with self.assertRaises(ValueError):
            dec.codebook[0, 0] = 1.0
        before = dec.decode(cap.psi, roles)
        # Mutating the caller's array after construction must not affect the decoder.
        cb[:] = 0.0
        after = dec.decode(cap.psi, roles)
        self.assertEqual(before, after)
        # Cache is bounded to two roles (the first one was evicted).
        self.assertLessEqual(len(dec._role_specs), 2)
        dec.clear_role_cache()
        self.assertEqual(len(dec._role_specs), 0)
        self.assertEqual(dec.decode(cap.psi, roles), before)

    def test_decode_many_shared_and_manifest_roles(self):
        cap1, names, cb, roles, idx1 = self._capsule(dim=128, k=8, m=32, seed=31)
        cap2, _, _, roles2, idx2 = self._capsule(dim=128, k=5, m=32, seed=32)
        dec = JointCodebookDecoder(names, cb, dim=128, namespace_seed=2026)
        shared = dec.decode_many([cap1, cap2], roles=roles)
        self.assertEqual(len(shared), 2)
        for cap in (cap1, cap2):
            self.assertEqual(shared[0 if cap is cap1 else 1], dec.decode(cap.psi, roles))
        manifest = dec.decode_many([cap1, cap2], refine_passes=8)
        self.assertEqual(manifest[0], dec.decode(cap1.psi, roles, refine_passes=8))
        self.assertEqual(manifest[1], dec.decode(cap2.psi, roles2, refine_passes=8))
        self.assertEqual(dec.decode_many([]), [])
        # Namespace seed mismatches or wrong capsule objects are rejected.
        other = HolographicThoughtCapsule(dim=128, namespace_seed=7)
        other.write_branch("r0", cb[0])
        with self.assertRaises(ValueError):
            dec.decode_many([other])
        with self.assertRaises(ValueError):
            dec.decode_many([object()])
        self.assertEqual(dec.decode(np.zeros(128), []), {})
        self.assertEqual(dec.decode_ranked(np.zeros(128), []), {})
        self.assertEqual(dec.decode_checked(np.zeros(128), []), {})

    def test_validation(self):
        names = ["a", "b"]
        _, cb = sample_unitary_codebook(names, 16)
        dec = JointCodebookDecoder(names, cb)
        for roles, kwargs in (
            (["r", "r"], {}),
            (["r"], {"refine_passes": -1}),
            (["r"], {"refine_passes": 257}),
            (["r"], {"refine_passes": True}),
            (["r"], {"refine_passes": "8"}),
            (["r"], {"restarts": -1}),
            (["r"], {"restarts": 65}),
            (["r"], {"restarts": True}),
        ):
            with self.assertRaises(ValueError):
                dec.decode(cb[0], roles, **kwargs)
        with self.assertRaises(ValueError):
            dec.decode(np.zeros(15), ["r"])
        with self.assertRaises(ValueError):
            dec.decode(np.full(16, np.nan), ["r"])
        with self.assertRaises(ValueError):
            JointCodebookDecoder(names, cb[:-1])
        with self.assertRaises(ValueError):
            JointCodebookDecoder([], np.zeros((0, 16)))
        with self.assertRaises(ValueError):
            JointCodebookDecoder(names, cb, dim=14)
        with self.assertRaises(ValueError):
            JointCodebookDecoder(names, cb, namespace_seed=-1)
        with self.assertRaises(ValueError):
            JointCodebookDecoder(names, cb, role_cache_size=-1)
        with self.assertRaises(ValueError):
            JointCodebookDecoder(names, cb, role_cache_size=True)
        bad = cb.copy()
        bad[0] = 0.0
        with self.assertRaises(ValueError):
            JointCodebookDecoder(names, bad)
        bad = cb.copy()
        bad[0, 0] = np.inf
        with self.assertRaises(ValueError):
            JointCodebookDecoder(names, bad)
        with self.assertRaises(ValueError):
            JointCodebookDecoder(None, cb)


if __name__ == "__main__":
    unittest.main()
