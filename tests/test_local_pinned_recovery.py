import unittest

from scripts.run_local_pinned_stat10_recovery import exact_result


class LocalRecoveryTests(unittest.TestCase):
    def test_exact_reproduction_gate_rejects_coercions_and_byte_differences(self):
        digest = '6f58e5c92515d34205ae47b29b0d06db74fcc832be4e8aea643e46a462498720'
        valid = dict(exact_binary_reproduction=True, changed_cells_vs_reference=0,
                     submission_sha256=digest, reference_sha256=digest)
        self.assertTrue(exact_result(valid))
        for change in ({'exact_binary_reproduction': 1}, {'changed_cells_vs_reference': False},
                       {'changed_cells_vs_reference': 0.0}, {'changed_cells_vs_reference': 1},
                       {'submission_sha256': 'def'}, {'submission_sha256': None, 'reference_sha256': None}):
            with self.subTest(change=change):
                self.assertFalse(exact_result({**valid, **change}))


if __name__ == '__main__':
    unittest.main()
