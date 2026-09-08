import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scripts.run_nested_seven_queue_r02 import validate_completed
from src.nested_seven_contract import ids_sha256, sha256


class CompletedCheckpointTests(unittest.TestCase):
    def test_cpu_model_state_hash_is_verified_and_tampering_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights = root/'quality.cbm'
            weights.write_bytes(b'fixture model state')
            producer = root/'producer.py'
            producer.write_text('fixture')
            job = {'id': 'job', 'source': 'stat_current', 'outer': 0, 'inner': 0,
                   'role': 'inner', 'seed': 42, 'fit_ids': ['a', 'b'], 'predict_ids': ['c'], 'output_dir': str(root)}
            job_path = root/'job.json'
            job_path.write_text(json.dumps(job))
            np.savez(root/'predictions.npz', item_id=np.array(['c']), probability=np.full((1, 11), .5))
            report = {'status': 'completed', 'job_id': 'job', 'source': 'stat_current', 'outer': 0, 'inner': 0,
                      'role': 'inner', 'seed': 42, 'fit_id_sha256': ids_sha256(['a', 'b']),
                      'predict_id_sha256': ids_sha256(['c']), 'prediction_sha256': sha256(root/'predictions.npz'),
                      'source_sha256': {'runner': sha256(producer), 'job': sha256(job_path)},
                      'checkpoints': [{'path': str(weights), 'model_state_sha256': sha256(weights)}]}
            (root/'fit_report.json').write_text(json.dumps(report))
            config = {'cpu_runner': str(producer), 'input_sha256': {str(producer): sha256(producer)}}
            validate_completed(job, config, job_path)
            weights.write_bytes(b'changed model state')
            with self.assertRaises(ValueError):
                validate_completed(job, config, job_path)


if __name__ == '__main__':
    unittest.main()
