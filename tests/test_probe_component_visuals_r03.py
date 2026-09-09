import numpy as np
import unittest

from scripts.probe_component_visuals_r03 import positive_area_mask


class PositiveAreaMaskTest(unittest.TestCase):
    def test_uses_triangle_corners_for_asymmetric_triangle(self):
        # The second face repeats its first corner.  Indexing coordinate
        # columns after advanced face indexing would not distinguish them.
        vertices = np.array([[0., 0., 0.], [3., 0., 0.], [0., 2., 0.], [0., 0., 5.]])
        faces = np.array([[0, 1, 2], [0, 1, 0]], dtype=np.int64)
        self.assertEqual(positive_area_mask(vertices, faces).tolist(), [True, False])


if __name__ == "__main__":
    unittest.main()
