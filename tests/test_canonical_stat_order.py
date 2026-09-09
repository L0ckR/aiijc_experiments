import importlib.util
from pathlib import Path
import unittest

import numpy as np

PATH = Path(__file__).resolve().parents[1] / "experiments/geometry/reports/20260909_geometry_signal_validation_r01/canonical_stat/canonical_order_r03.py"
SPEC = importlib.util.spec_from_file_location("canonical_order_r03", PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class CanonicalOrderTests(unittest.TestCase):
    def test_duplicate_vertices_faces_and_winding_survive_row_permutations(self):
        vertices = np.array([[0., 0., 0.], [1., 0., 1.], [0., 2., 0.], [0., 0., 0.], [1., 0., 1.]])
        faces = np.array([[0, 1, 2], [1, 2, 0], [0, 2, 1], [3, 4, 2], [0, 1, 2]])
        expected_v, expected_f = MODULE.canonical_order(vertices, faces)
        original_triangles = sorted(map(tuple, vertices[faces].reshape(-1, 9)))
        for seed in range(10):
            rng = np.random.default_rng(seed)
            order = rng.permutation(len(vertices))
            inverse = np.empty(len(vertices), dtype=int)
            inverse[order] = np.arange(len(vertices))
            v, f = MODULE.canonical_order(vertices[order], inverse[faces[rng.permutation(len(faces))]])
            np.testing.assert_array_equal(v, expected_v)
            np.testing.assert_array_equal(v[f], expected_v[expected_f])
            self.assertEqual(len(v), len(vertices))
            self.assertEqual(len(f), len(faces))
            self.assertEqual(sorted(map(tuple, v[f].reshape(-1, 9))), original_triangles)

    def test_correlated_coordinate_components_are_not_sorted_independently(self):
        vertices = np.array([[0., 1., 2.], [2., 0., 1.], [1., 2., 0.]])
        faces = np.array([[0, 1, 2], [2, 1, 0], [1, 0, 2]])
        v, f = MODULE.canonical_order(vertices, faces)
        other_v, other_f = MODULE.canonical_order(vertices, faces[::-1])
        np.testing.assert_array_equal(v[f], other_v[other_f])

    def test_invalid_index_is_rejected_without_repair(self):
        with self.assertRaises(ValueError):
            MODULE.canonical_order(np.zeros((3, 3)), np.array([[0, 1, 3]]))


if __name__ == "__main__":
    unittest.main()
