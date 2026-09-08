import unittest

import numpy as np
from scripts.evaluate_nested_seven_stack import fixed_baseline, fit_meta, meta_predict


class NestedMetaTests(unittest.TestCase):
    def test_stat_cannot_change_any_quality_source_column(self):
        p = np.random.default_rng(3).uniform(.01, .99, (30, 11, 7))
        q, d = fixed_baseline(p)
        changed = p.copy()
        changed[:, :, 2] = 1-p[:, :, 2]
        q2, d2 = fixed_baseline(changed)
        np.testing.assert_array_equal(q, q2)
        self.assertTrue(np.any(d != d2))

    def test_same_label_meta_does_not_consume_other_target_columns(self):
        rng = np.random.default_rng(11)
        p = rng.uniform(.01, .99, (40, 11, 7))
        y = rng.integers(0, 2, (40, 11))
        models = fit_meta(p, y, 7, 42)
        before = meta_predict(models, p, 7)
        changed = p.copy()
        changed[:, 2, :] = 1-changed[:, 2, :]
        after = meta_predict(models, changed, 7)
        np.testing.assert_array_equal(before[:, [j for j in range(11) if j != 2]],
                                      after[:, [j for j in range(11) if j != 2]])


if __name__ == '__main__':
    unittest.main()
