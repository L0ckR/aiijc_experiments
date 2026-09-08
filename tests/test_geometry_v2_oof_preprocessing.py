import unittest

import numpy as np

from scripts.train_geometry_v2_oof_refit import normalize_block


class GeometryV2OOFPreprocessingTests(unittest.TestCase):
    def test_fit_only_scalers_handle_missing_and_held_sentinel(self):
        fit = np.array([0, 1])
        raw = np.array([[1.0, np.nan], [3.0, np.nan], [1_000_000.0, 9.0]])
        geom2 = np.array([[2.0, np.nan], [4.0, np.nan], [999_999.0, 7.0]])
        base, raw_median, raw_mean, raw_std = normalize_block(raw, fit)
        aux, aux_median, aux_mean, aux_std = normalize_block(geom2, fit)
        self.assertTrue(np.isfinite(base).all() and np.isfinite(aux).all())
        self.assertTrue(np.array_equal(raw_median, [2.0, 0.0]))
        self.assertTrue(np.array_equal(aux_median, [3.0, 0.0]))
        self.assertTrue(np.array_equal(raw_mean, [2.0, 0.0]))
        self.assertTrue(np.array_equal(aux_mean, [3.0, 0.0]))
        self.assertTrue(np.array_equal(raw_std, [1.0, 1e-6]))
        self.assertTrue(np.array_equal(aux_std, [1.0, 1e-6]))
        self.assertEqual(base[2, 0], 10.0)
        self.assertEqual(aux[2, 0], 10.0)
        reconstructed = np.clip((np.where(np.isfinite(geom2), geom2, aux_median) - aux_mean) / aux_std, -10, 10).astype(np.float32)
        self.assertTrue(np.array_equal(aux, reconstructed))
        state = {"raw_median": raw_median, "raw_mean": raw_mean, "raw_std": raw_std,
                 "geom2_median": aux_median, "geom2_mean": aux_mean, "geom2_std": aux_std}
        self.assertEqual(set(state), {"raw_median", "raw_mean", "raw_std", "geom2_median", "geom2_mean", "geom2_std"})
        zero_aux = np.zeros_like(aux)
        self.assertTrue(np.array_equal(zero_aux, np.zeros((3, 2), dtype=np.float32)))


if __name__ == '__main__':
    unittest.main()
