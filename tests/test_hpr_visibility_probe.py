import importlib.util
import unittest
import numpy as np


class HPRContract(unittest.TestCase):
    def method(self):
        self.assertIsNotNone(importlib.util.find_spec('scripts.hpr_visibility_probe'), 'HPR implementation missing')
        from scripts.hpr_visibility_probe import visible_indices
        return visible_indices

    def test_hidden_concentric_surface(self):
        fn = self.method()
        rng = np.random.default_rng(42)
        directions = rng.normal(size=(128, 3)); directions /= np.linalg.norm(directions, axis=1)[:, None]
        points = np.vstack([directions, directions * 2])
        visible = fn(points, np.zeros(3), 100.)
        self.assertTrue(set(visible).issubset(set(range(128))))
        self.assertGreater(len(visible), 100)

    def test_translation_scale_invariance(self):
        fn = self.method()
        p = np.random.default_rng(43).normal(size=(100,3)); camera = np.array([0.,0.,5.])
        self.assertEqual(set(fn(p,camera,100)), set(fn(p*7+3,camera*7+3,700)))

    def test_camera_on_point_rejected(self):
        fn = self.method()
        with self.assertRaises(ValueError): fn(np.eye(3),np.array([1,0,0]),100)


if __name__ == '__main__': unittest.main()
