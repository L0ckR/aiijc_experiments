import unittest
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

from scripts.run_nested_quality_ap_after_completion import main, ready, sha


class NestedQualityApGateTests(unittest.TestCase):
    def test_only_matching_completed_supervisor_unlocks_posthoc(self):
        spec = {'config_sha256': 'config', 'orchestration_sha256': 'orchestration'}
        running = {**spec, 'status': 'running'}
        self.assertFalse(ready(running, spec))
        self.assertTrue(ready({**running, 'status': 'completed'}, spec))
        for field in ('config_sha256', 'orchestration_sha256', 'status'):
            with self.subTest(field=field), self.assertRaises(ValueError):
                ready({**running, field: 'other'}, spec)
        with self.assertRaises(RuntimeError):
            ready({**running, 'status': 'failed'}, spec)

    def test_completed_job_uses_result_hash_from_supervisor_event(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            evaluation = root/'evaluation'; evaluation.mkdir()
            (evaluation/'results.json').write_text('{}')
            supervisor = root/'supervisor.json'
            supervisor.write_text(json.dumps({'status': 'completed', 'config_sha256': 'c',
                'orchestration_sha256': 'o', 'events': [{'stage': 'completed',
                'results_sha256': sha(evaluation/'results.json')}]}))
            spec = {'source_sha256': {}, 'supervisor_status': str(supervisor),
                    'config_sha256': 'c', 'orchestration_sha256': 'o', 'max_wait_seconds': 5,
                    'evaluation': str(evaluation), 'runner': 'diagnostic.py', 'config': 'config.json',
                    'output': str(root/'addendum'), 'status_path': str(root/'job.json')}
            spec_path = root/'spec.json'; spec_path.write_text(json.dumps(spec))

            def write_result(command, check):
                out = Path(command[-1]); out.mkdir()
                (out/'quality_ap_addendum.json').write_text('{"status":"completed"}')

            with patch('scripts.run_nested_quality_ap_after_completion.subprocess.run', side_effect=write_result) as run:
                main(spec_path)
                run.assert_called_once()
            self.assertEqual(json.loads((root/'job.json').read_text())['status'], 'completed')


if __name__ == '__main__':
    unittest.main()
