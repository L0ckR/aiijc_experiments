import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
from src.nested_seven_contract import ids_sha256, load_predictions, validate_job, validate_plan


def fixture_plan():
    ids = [f'item{i:02d}' for i in range(12)]
    rows = []
    for outer in range(3):
        held = ids[outer*4:(outer+1)*4]
        train = [x for x in ids if x not in held]
        cal, dev = train[:2], train[2:]
        inner = []
        for k in range(3):
            val = dev[k*2:(k+1)*2]
            inner.append({'inner': k, 'fit_ids': [x for x in dev if x not in val], 'val_ids': val})
        rows.append({'outer': outer, 'dev_ids': dev, 'cal_ids': cal, 'held_ids': held, 'inner_splits': inner})
    return {'schema': 'nested_seven_splits_v1', 'item_ids': ids, 'outer_splits': rows}


class NestedSevenContractTests(unittest.TestCase):
    def test_rejects_held_and_calibration_contamination(self):
        plan = fixture_plan()
        validate_plan(plan)
        for key in ('held_ids', 'cal_ids'):
            bad = copy.deepcopy(plan)
            bad['outer_splits'][0]['inner_splits'][0]['fit_ids'][0] = bad['outer_splits'][0][key][0]
            with self.assertRaises(ValueError):
                validate_plan(bad)

    def test_job_ids_must_equal_frozen_plan_even_with_recomputed_hash(self):
        plan = fixture_plan()
        inner = plan['outer_splits'][0]['inner_splits'][0]
        job = {'source': 'siglip_current', 'outer': 0, 'inner': 0, 'role': 'inner',
               'fit_ids': inner['fit_ids'].copy(), 'predict_ids': inner['val_ids'].copy()}
        job.update(fit_ids_sha256=ids_sha256(job['fit_ids']), predict_ids_sha256=ids_sha256(job['predict_ids']))
        validate_job(job, plan)
        job['fit_ids'][0] = plan['outer_splits'][0]['held_ids'][0]
        job['fit_ids_sha256'] = ids_sha256(job['fit_ids'])
        with self.assertRaises(ValueError):
            validate_job(job, plan)

    def test_rejects_reordered_predictions_and_nonfinite_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'p.npz'
            x = np.full((2, 11), .5)
            np.savez(p, item_id=np.array(['a', 'b']), probability=x)
            np.testing.assert_array_equal(load_predictions(p, ['a', 'b']), x)
            with self.assertRaises(ValueError):
                load_predictions(p, ['b', 'a'])
            x[0, 2] = np.nan
            np.savez(p, item_id=np.array(['a', 'b']), probability=x)
            with self.assertRaises(ValueError):
                load_predictions(p, ['a', 'b'])


if __name__ == '__main__':
    unittest.main()
