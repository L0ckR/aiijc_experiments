import unittest
from scripts.supervise_nested_seven_r02 import require_replay, validate_lane


class SupervisorContract(unittest.TestCase):
    def test_no_terminal_success_for_partial_or_failed_lane(self):
        state = dict(lane='gpu', config_sha256='pin', status='completed',
                     completed={'one': {}}, total_jobs=2, active={}, failed={})
        with self.assertRaises(ValueError):
            validate_lane(state, 'pin', 'gpu', {'completed'})
        state['total_jobs'] = 1
        self.assertTrue(validate_lane(state, 'pin', 'gpu', {'completed'}))
        state['failed'] = {'two': {'error': 'bad'}}
        with self.assertRaises(RuntimeError):
            validate_lane(state, 'pin', 'gpu', {'completed'})

    def test_replay_gate_rejects_false_truthy_and_relaxed_tolerance(self):
        result = dict(status='completed', passed=True, labels_read=False,
                      fit_performed=False, raw_rtol=0, raw_atol=1e-6, raw_max_abs=0.)
        require_replay(result)
        for changes in ({'passed': 'true'}, {'raw_max_abs': float('nan')},
                        {'raw_atol': 1e-3}, {'labels_read': True}, {'raw_max_abs': 2e-6}):
            with self.assertRaises(ValueError):
                require_replay({**result, **changes})


if __name__ == '__main__':
    unittest.main()
