"""Regression for r01's terminal aggregation failure contract."""
import unittest

from scripts.extract_component_own_sphere_screen_v2 import unexpected_records


class AggregationContractTest(unittest.TestCase):
    def test_success_and_explicit_unavailable_are_not_unexpected(self):
        records = [
            {"item_id": "success", "failure": None},
            {"item_id": "unavailable", "failure": {"kind": "explicit_unavailable_geometry"}},
        ]
        self.assertEqual(unexpected_records(records), [])

    def test_unexpected_failure_rejects_completion(self):
        records = [
            {"item_id": "success", "failure": None},
            {"item_id": "bug", "failure": {"kind": "unexpected", "type": "ValueError"}},
        ]
        self.assertEqual([row["item_id"] for row in unexpected_records(records)], ["bug"])


if __name__ == "__main__":
    unittest.main()
