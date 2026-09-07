import unittest
import numpy as np
from scripts.full_oof_stacking import historical_reference

class HistoricalReferenceTest(unittest.TestCase):
    def test_source_reordering_preserves_historical_recipe(self):
        names = ['base_image', 'runA_image', 'runB_image', 'base_geometry', 'stat_v1_geometry']
        p = np.broadcast_to(np.array([.1, .2, .8, .3, .5]), (2, 11, 5)).copy()
        weights = np.tile([.1, .2, .3, .4], (11, 1))
        config = dict(source_names=names, historical_weights=weights.tolist())
        expected = .1*.1 + .2*.2 + .3*.3 + .8*.4
        result = historical_reference(p, config)
        np.testing.assert_allclose(result, expected)
        order = [3, 0, 4, 2, 1]
        reordered = dict(config, source_names=[names[i] for i in order])
        np.testing.assert_allclose(historical_reference(p[:, :, order], reordered), result)
        self.assertFalse(np.allclose((p[:, :, :4]*weights).sum(2), result))

    def test_duplicate_source_names_fail(self):
        with self.assertRaises(ValueError):
            historical_reference(np.zeros((2, 11, 5)), dict(source_names=['base_image']*5, historical_weights=np.ones((11, 4)).tolist()))
