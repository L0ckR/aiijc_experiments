import hashlib
from pathlib import Path
import tempfile
import unittest
import numpy as np
from src.canonical_stat_features import canonical_order, canonical_statistics
from scripts.extract_canonical_stat_screen import one


class CanonicalScreenTests(unittest.TestCase):
    def test_duplicate_coordinates_preserve_oriented_triangles(self):
        v = np.asarray([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 0.]])
        f = np.asarray([[0, 1, 2], [3, 2, 1], [0, 1, 2]])
        order = np.asarray([3, 2, 1, 0]); inverse = np.argsort(order)
        a = canonical_order(v, f); b = canonical_order(v[order], inverse[f[::-1]])
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[0][a[1]], b[0][b[1]])
        self.assertEqual(len(a[0]), 4); self.assertEqual(len(a[1]), 3)
        def bag(triangles):
            return sorted(map(tuple, triangles.reshape(len(triangles), 9).tolist()))
        self.assertEqual(bag(v[f]), bag(a[0][a[1]]))

    def test_resource_worker_checks_mesh_and_replays_permutation(self):
        v = np.asarray([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        f = np.asarray([[0, 1, 2]])
        names = list(canonical_statistics(v, f))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'input.npz'; np.savez(path, vertices=v, faces=f)
            h = hashlib.sha256(path.read_bytes()).hexdigest()
            task = ('object', str(path), h, names, 42, True, tmp, 'fixed-config')
            item, row, raw, _ = one(task)
            self.assertEqual(item, 'object'); self.assertTrue(np.isfinite(row).all())
            self.assertEqual(raw.shape, row.shape)
            with np.load(Path(tmp)/'object.npz', allow_pickle=False) as result:
                np.testing.assert_array_equal(result['features'], row)
                self.assertEqual(result['mesh_sha256'].item(), h)
            with self.assertRaisesRegex(ValueError, 'Mesh pin changed'):
                one(('object', str(path), 'wrong', names, 42, True, tmp, 'fixed-config'))


if __name__ == '__main__':
    unittest.main()
