import json
from pathlib import Path
import tempfile
import unittest
from scripts.supervise_nested_seven_r03 import sha256, validate_previous_replay


class PreviousReplayContract(unittest.TestCase):
    def test_replay_must_cover_the_exact_current_fit_and_predictions(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fit = dict(checkpoint_sha256='c'*64, predictions_sha256='p'*64)
            (root/'fit_report.json').write_text(json.dumps(fit))
            replay = dict(status='completed', passed=True, labels_read=False, fit_performed=False,
                          raw_rtol=0, raw_atol=1e-6, raw_max_abs=0, job_id='one',
                          fit_report_sha256=sha256(root/'fit_report.json'), **fit)
            path = root/'replay.json'
            path.write_text(json.dumps(replay))
            previous = dict(path=str(path), sha256=sha256(path))
            validate_previous_replay(previous, 'one', {'output_dir':str(root)}, fit)
            for changed in ({**fit, 'predictions_sha256':'changed'}, {**fit, 'checkpoint_sha256':'changed'}):
                with self.assertRaises(ValueError):
                    validate_previous_replay(previous, 'one', {'output_dir':str(root)}, changed)
            (root/'fit_report.json').write_text('changed metadata')
            with self.assertRaises(ValueError):
                validate_previous_replay(previous, 'one', {'output_dir':str(root)}, fit)


if __name__ == '__main__':
    unittest.main()
