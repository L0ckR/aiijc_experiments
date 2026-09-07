import unittest
import numpy as np
from scripts.extract_clip_aesthetics import aesthetic_features


class AestheticTest(unittest.TestCase):
    def test_normalization_and_view_statistics(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(2, 6, 1024)).astype(np.float32)
        proj = rng.normal(size=(1024, 768)).astype(np.float32)
        weight = rng.normal(size=(1, 768)).astype(np.float32)
        a = aesthetic_features(x, proj, weight, np.array([2.]))
        b = aesthetic_features(x * 3, proj, weight, np.array([2.]))
        self.assertEqual(a.shape, (2, 10))
        np.testing.assert_allclose(a, b, atol=2e-5)
        np.testing.assert_allclose(a[:, 6], a[:, :6].mean(1), atol=1e-6)
        np.testing.assert_allclose(a[:, 7], a[:, :6].min(1))
        np.testing.assert_allclose(a[:, 8], a[:, :6].max(1))
        with self.assertRaises(ValueError):
            aesthetic_features(x * 0, proj, weight, np.array([2.]))
