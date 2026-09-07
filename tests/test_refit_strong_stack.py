import unittest
import numpy as np
from scripts.refit_strong_same_label_stack import reconstruct


class SavedHeldReconstruction(unittest.TestCase):
    def fixture(self):
        splits={f'o{o}_s42_held':np.array([i]) for o,i in enumerate([2,0,1])}
        raw={f'logistic_same_label_s42_o{o}_held':np.full((1,11),i/10) for o,i in enumerate([2,0,1])}
        return raw,splits

    def test_reorders_held_rows_exactly_once(self):
        raw,splits=self.fixture();p=reconstruct(raw,splits,42,3)
        np.testing.assert_allclose(p[:,0],[0.,.1,.2])

    def test_duplicate_and_missing_rejected(self):
        raw,splits=self.fixture();splits['o2_s42_held']=np.array([0])
        with self.assertRaises(ValueError):reconstruct(raw,splits,42,3)

    def test_nonfinite_rejected(self):
        raw,splits=self.fixture();raw['logistic_same_label_s42_o0_held'][0,0]=np.nan
        with self.assertRaises(ValueError):reconstruct(raw,splits,42,3)
