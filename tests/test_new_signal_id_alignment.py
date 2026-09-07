"""Prevent silently permuted or incomplete prediction/feature joins."""
import unittest
import numpy as np
from scripts.train_new_signal_oof_refit import indexer


class SignalAlignmentTests(unittest.TestCase):
    def test_reorders_features_to_requested_ids(self):
        values = np.asarray([30, 10, 20])
        selected = indexer(['c', 'a', 'b'], ['b', 'c', 'a'])
        np.testing.assert_array_equal(values[selected], [20, 30, 10])

    def test_missing_id_fails_instead_of_using_last_row(self):
        with self.assertRaises(AssertionError):
            indexer(['a', 'b'], ['b', 'missing'])

    def test_duplicate_sources_and_requests_are_rejected(self):
        for source, wanted in [(['a', 'a'], ['a']), (['a', 'b'], ['a', 'a'])]:
            with self.subTest(source=source, wanted=wanted):
                with self.assertRaises(AssertionError):
                    indexer(source, wanted)


if __name__ == '__main__':
    unittest.main()
