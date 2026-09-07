import unittest
import numpy as np
from scripts.screen_feature_ideas import screening_split, masked_geometry, feature_variants, mask_descriptor


class ScreenTest(unittest.TestCase):
    def test_descriptor_masks_preserve_shape_and_source(self):
        x = np.ones((2,6,8), dtype=np.float32)
        pooled=mask_descriptor(x,'pooled');patch=mask_descriptor(x,'patch')
        np.testing.assert_array_equal(pooled+patch,x)
        self.assertEqual(pooled[...,4:].sum(),0)
        self.assertEqual(patch[...,:4].sum(),0)
        np.testing.assert_array_equal(x,np.ones_like(x))
        with self.assertRaises(ValueError):mask_descriptor(x[...,:7],'both')

    def test_expansion_preserves_calibration_and_contains_original_parts(self):
        rng = np.random.default_rng(7)
        y = (rng.random((9000, 11)) < .2).astype(int)
        folds = np.repeat([0, 1, 2], 3000)
        small = screening_split(y, folds)
        large = screening_split(y, folds, expanded=True)
        np.testing.assert_array_equal(small[1], large[1])
        self.assertTrue(set(small[0]).issubset(large[0]))
        self.assertTrue(set(small[2]).issubset(large[2]))
        joined = np.concatenate(large)
        self.assertEqual(len(joined), len(np.unique(joined)))
        self.assertFalse(np.any(folds[joined] == 0))

    def test_incremental_local_preserves_selected_without_duplicates(self):
        variants = feature_variants('local_increment', {'local': ['a', 'b']}, ['a', 'c'], [])
        self.assertEqual(variants, {'selected': ['a', 'c'], 'selected_local': ['a', 'c', 'b']})

    def test_group_campaign_changes_only_one_group(self):
        groups = {name: [name] for name in ['base', 'tri', 'render', 'topology', 'local', 'ratio']}
        variants = feature_variants('groups', groups, [], [])
        self.assertEqual(next(iter(variants)), 'base')
        for group in ['tri', 'render', 'topology', 'local', 'ratio']:
            self.assertEqual(variants['base_' + group], ['base', group])

    def test_split_disjoint_reproducible_and_excludes_fold_zero(self):
        rng = np.random.default_rng(42)
        y = (rng.random((9000, 11)) < .2).astype(int)
        folds = np.repeat([0, 1, 2], 3000)
        parts = screening_split(y, folds)
        again = screening_split(y, folds)
        for a, b in zip(parts, again):
            np.testing.assert_array_equal(a, b)
            self.assertFalse(np.any(folds[a] == 0))
        joined = np.concatenate(parts)
        self.assertEqual(len(joined), len(np.unique(joined)))
        self.assertTrue(np.all(folds[parts[0]] == 2))
        self.assertTrue(np.all(folds[parts[1]] == 1))

    def test_ablation_preserves_shape_without_mutating_inputs(self):
        x = np.ones((3, 2), dtype=np.float32)
        z = masked_geometry(x, ['a', 'b'], {'b'})
        np.testing.assert_array_equal(z, [[0, 1]] * 3)
        np.testing.assert_array_equal(x, np.ones_like(x))
