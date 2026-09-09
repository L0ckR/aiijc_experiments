import tempfile
from pathlib import Path
import unittest

import numpy as np

from scripts.benchmark_localized_edge_head import paired_views, standardize_train_only, validate_completion
from scripts.extract_localized_edge_dino import edge_summary, validate_images, validate_cameras
from scripts.render_twelve_view_probe import directions


class LocalizedEdgeHeadContractTests(unittest.TestCase):
    def test_scaler_statistics_ignore_calibration_and_screen_values(self):
        values = np.arange(30, dtype="f4").reshape(10, 3)
        altered = values.copy()
        altered[4:] += 10000
        left, mean, std = standardize_train_only(values, np.arange(4))
        right, other_mean, other_std = standardize_train_only(altered, np.arange(4))
        np.testing.assert_array_equal(mean, other_mean)
        np.testing.assert_array_equal(std, other_std)
        np.testing.assert_array_equal(left[:4], right[:4])

    def test_matched_token_count_preserves_normal_context(self):
        normal = np.arange(48, dtype="f4").reshape(2, 6, 4)
        overlay = -normal
        baseline = paired_views(normal, overlay, "normal_duplicate")
        candidate = paired_views(normal, overlay, "localized_overlay")
        self.assertEqual(baseline.shape, candidate.shape)
        np.testing.assert_array_equal(candidate[:, :6], baseline[:, :6])
        np.testing.assert_array_equal(baseline[:, 6:], normal)
        np.testing.assert_array_equal(candidate[:, 6:], overlay)
        with self.assertRaises(ValueError):
            paired_views(normal, overlay, "unknown")

    def test_marginal_edge_summaries_do_not_encode_pixel_locations(self):
        rng = np.random.default_rng(42)
        maps = rng.integers(0, 5, (6, 336, 336, 3)).astype("f4") / 4
        shuffled = maps.reshape(6, -1, 3)[:, rng.permutation(336 * 336)].reshape(maps.shape)
        self.assertEqual(edge_summary(maps).shape, (72,))
        np.testing.assert_array_equal(edge_summary(maps), edge_summary(shuffled))

    def test_incomplete_features_and_wrong_image_schema_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                validate_completion({"status": "failed"}, Path(tmp), ["sample"])
        with self.assertRaises(ValueError):
            validate_images(np.zeros((6, 336, 336, 3), dtype="f4"), np.zeros((6, 336, 336, 3), dtype="f4"))

    def test_camera_order_is_part_of_the_pair_contract(self):
        matrices = np.asarray(directions()[:6])
        self.assertEqual(len(validate_cameras(matrices)), 64)
        with self.assertRaises(ValueError):
            validate_cameras(matrices[::-1])


if __name__ == "__main__":
    unittest.main()
