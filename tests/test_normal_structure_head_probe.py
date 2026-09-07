import tempfile
import unittest
from pathlib import Path
import numpy as np
from scripts.normal_structure_head_probe import load_per_object_extra, fit_standardize, require_audited_cache


class NormalFeatureContract(unittest.TestCase):
    def make_cache(self, directory, ids=('b', 'a'), width=66, names=None, values=None):
        path = Path(directory) / 'features.npz'
        np.savez(path, item_id=np.array(ids), features=np.array(values) if values is not None else np.arange(len(ids)*width).reshape(len(ids), width), feature_names=np.array(names) if names is not None else np.array([f'n{i}' for i in range(width)]))
        return path

    def test_alignment_without_neighbor_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            x, names = load_per_object_extra(self.make_cache(directory), ['a', 'b'])
            self.assertEqual(x.shape, (2, 66))
            self.assertEqual(x[0, 0], 66)
            self.assertEqual(len(names), 66)

    def test_duplicate_and_missing_ids_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            for ids in [('a', 'a'), ('a', 'c')]:
                with self.assertRaises(ValueError):
                    load_per_object_extra(self.make_cache(directory, ids), ['a', 'b'])

    def test_wrong_width_and_duplicate_names_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                load_per_object_extra(self.make_cache(directory, width=65), ['a', 'b'])
            with self.assertRaises(ValueError):
                load_per_object_extra(self.make_cache(directory, names=['same']*66), ['a', 'b'])

    def test_nonfinite_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                load_per_object_extra(self.make_cache(directory, values=np.full((2, 66), np.nan)), ['a', 'b'])

    def test_scaling_fit_only_constant_safe_and_clipped(self):
        x=np.array([[1.,5.],[3.,5.],[1000.,1000.]],np.float32)
        transformed, mean, std=fit_standardize(x,np.array([0,1]))
        np.testing.assert_array_equal(mean,[2.,5.])
        self.assertTrue(np.isfinite(transformed).all())
        self.assertTrue((np.abs(transformed)<=10).all())
        x[2]=[-999.,-999.]
        _, mean2, std2=fit_standardize(x,np.array([0,1]))
        np.testing.assert_array_equal(mean,mean2)
        np.testing.assert_array_equal(std,std2)

    def test_unreviewed_and_changed_cache_rejected(self):
        with self.assertRaises(ValueError):
            require_audited_cache({'audited_extra_sha256':None})
        with tempfile.TemporaryDirectory() as directory:
            path=self.make_cache(directory)
            with self.assertRaises(ValueError):
                require_audited_cache({'audited_extra_sha256':'0'*64,'extra_features':str(path)})


if __name__ == '__main__':
    unittest.main()
