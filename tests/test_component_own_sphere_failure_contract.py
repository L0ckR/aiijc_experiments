import unittest

import numpy as np

from scripts.extract_component_own_sphere_screen import UnavailableGeometryError, validate_geometry_or_unavailable


class ComponentFailureContractTest(unittest.TestCase):
    def test_empty_or_zero_area_is_explicitly_unavailable(self):
        vertices = np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]])
        faces = np.array([[0, 1, 2]], dtype=np.int64)
        with self.assertRaises(UnavailableGeometryError):
            validate_geometry_or_unavailable(vertices, faces)

    def test_schema_bug_is_not_reclassified_as_unavailable(self):
        vertices = np.zeros((3, 2), dtype=np.float64)
        faces = np.array([[0, 1, 2]], dtype=np.int64)
        with self.assertRaises(ValueError) as caught:
            validate_geometry_or_unavailable(vertices, faces)
        self.assertNotIsInstance(caught.exception, UnavailableGeometryError)


if __name__ == "__main__":
    unittest.main()
