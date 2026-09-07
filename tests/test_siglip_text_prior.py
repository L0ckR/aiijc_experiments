import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.siglip_aligned_text_prior_screen import load_auxiliary, standardize_train_only


class SiglipTextPriorTests(unittest.TestCase):
    def test_standardization_fit_is_independent_of_extreme_held_rows(self):
        values = np.array([[1.0, 4.0], [3.0, 8.0], [5.0, 12.0], [7.0, 16.0]], dtype=np.float32)
        train = np.array([0, 1])
        first, first_meta = standardize_train_only(values, train)
        changed = values.copy()
        changed[2:] = np.array([[1e20, -1e20], [-1e20, 1e20]], dtype=np.float32)
        second, second_meta = standardize_train_only(changed, train)
        np.testing.assert_array_equal(first[train], second[train])
        self.assertEqual(first_meta, second_meta)

    def test_load_auxiliary_rejects_low_alignment_marker(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            (cache / "complete.json").write_text(json.dumps({
                "rows": 3074, "shape": [3074, 6, 44], "labels_read": False,
                "alignment_min_cosine": 0.9989,
            }))
            with self.assertRaisesRegex(ValueError, "cache contract"):
                load_auxiliary(cache, [str(i) for i in range(3074)])

    def test_load_auxiliary_rejects_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            (cache / "complete.json").write_text(json.dumps({
                "rows": 3074, "shape": [3074, 6, 44], "labels_read": False,
                "alignment_min_cosine": 0.999,
            }))
            ids = [str(i) for i in range(3074)]
            duplicated = ids.copy()
            duplicated[-1] = duplicated[0]
            pd.DataFrame({"item_id": duplicated}).to_csv(cache / "ids.csv", index=False)
            # Pandas rejects the non-unique index before the runner's explicit
            # ValueError branch; either exception is fail-closed.
            with self.assertRaises((ValueError, pd.errors.InvalidIndexError)):
                load_auxiliary(cache, ids)


if __name__ == "__main__":
    unittest.main()
