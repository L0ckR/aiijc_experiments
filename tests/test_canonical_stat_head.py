import unittest
import numpy as np
import pandas as pd
from src.config import TARGET_COLUMNS
from scripts.benchmark_canonical_stat_screen import paired_frames, targets


class CanonicalHeadTests(unittest.TestCase):
    def test_fractional_label_cannot_silently_truncate(self):
        frame = pd.DataFrame(np.zeros((2, 11)), columns=TARGET_COLUMNS)
        self.assertEqual(targets(frame).dtype, np.dtype('i1'))
        frame.iloc[0, 0] = .9
        with self.assertRaisesRegex(ValueError, 'before casting'):
            targets(frame)

    def test_only_declared_stat_family_changes(self):
        base = pd.DataFrame({'stat': [1., 3.], 'fixed': [2., np.nan]}, index=['b', 'a'])
        frames, fixed = paired_frames(base, ['stat'], np.asarray([[1.], [3.]]), np.asarray([[7.], [8.]]))
        self.assertEqual(fixed, ['fixed'])
        for frame in frames.values():
            self.assertTrue(frame[fixed].equals(base[fixed]))
            self.assertEqual(frame.index.tolist(), ['b', 'a'])
        self.assertEqual(frames['raw_v2']['stat'].tolist(), [1., 3.])
        self.assertEqual(frames['canonical_v2']['stat'].tolist(), [7., 8.])


if __name__ == '__main__':
    unittest.main()
