import unittest
import unicodedata

import numpy as np

from holoneuralese.semantic_rff import (
    BochnerUnitaryEncoder,
    lightweight_text_embedding,
)


class TestUnicodeTextFeatures(unittest.TestCase):
    def test_ascii_case_and_separator_behavior_is_unchanged(self):
        actual = lightweight_text_embedding("key / 42", d_emb=128)
        self.assertEqual(actual.shape, (128,))
        self.assertAlmostEqual(float(np.linalg.norm(actual)), 1.0, places=12)
        # Deterministic outputs must be unchanged by ASCII case and separators.
        np.testing.assert_array_equal(
            actual,
            lightweight_text_embedding("KEY   42", d_emb=128),
        )
        # Cached vectors are returned as writable copies: mutating a result
        # must not contaminate later calls.
        cached_a = lightweight_text_embedding("cache isolation phrase", d_emb=64)
        baseline = cached_a.copy()
        cached_a[0] += 123.0
        cached_b = lightweight_text_embedding("cache isolation phrase", d_emb=64)
        np.testing.assert_array_equal(cached_b, baseline)
        with self.assertRaises(ValueError):
            lightweight_text_embedding(123)
        # Unitary text encoding cache: same-parameter instances reuse cached
        # vectors, returned arrays are isolated copies, and custom embeddings
        # bypass the cache.
        enc = BochnerUnitaryEncoder(dim=64, d_emb=16)
        vec_a = enc.encode_text("unitary cache phrase")
        baseline = vec_a.copy()
        vec_a[0] += 77.0
        vec_b = BochnerUnitaryEncoder(dim=64, d_emb=16).encode_text(
            "unitary cache phrase"
        )
        np.testing.assert_array_equal(vec_b, baseline)
        custom_embedding = np.ones(16)
        custom = enc.encode_text("unitary cache phrase", custom_embedding=custom_embedding)
        np.testing.assert_allclose(
            custom, enc.encode_embedding(custom_embedding), atol=0.0
        )
        self.assertFalse(np.allclose(custom, baseline))
        with self.assertRaises(ValueError):
            enc.encode_text(123)

    def test_unicode_scripts_remain_nonempty_and_distinct(self):
        phrases = [
            "сеть данные сервер",
            "شبكة بيانات خادم",
            "नेटवर्क डेटा सर्वर",
            "网络 数据 服务器",
            "ネットワーク データ サーバー",
            "δίκτυο δεδομένα διακομιστής",
        ]
        vectors = [lightweight_text_embedding(text) for text in phrases]
        for text, vector in zip(phrases, vectors):
            with self.subTest(text=text):
                self.assertTrue(np.all(np.isfinite(vector)))
                self.assertGreater(np.linalg.norm(vector), 0.99)
                self.assertGreater(np.count_nonzero(vector), 1)
        self.assertEqual(len({vector.tobytes() for vector in vectors}), len(phrases))

    def test_nfkc_and_composed_vietnamese_are_equivalent(self):
        pairs = (
            ("key 42", "ｋｅｙ ４２"),
            ("mã khóa", unicodedata.normalize("NFD", "mã khóa")),
            ("κλειδί δίκτυο", "ΚΛΕΙΔΊ ΔΊΚΤΥΟ"),
        )
        for left, right in pairs:
            with self.subTest(left=left):
                np.testing.assert_array_equal(
                    lightweight_text_embedding(left),
                    lightweight_text_embedding(right),
                )

    def test_vietnamese_tone_marks_are_not_discarded(self):
        variants = "ma má mà mả mã mạ ba bá bà bả bã bạ la lá là lả lã lạ co có cò cỏ cõ cọ".split()
        vectors = [lightweight_text_embedding(text) for text in variants]
        self.assertEqual(len({vector.tobytes() for vector in vectors}), len(variants))


if __name__ == "__main__":
    unittest.main()
