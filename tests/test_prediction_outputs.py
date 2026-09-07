import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from src.config import TARGET_COLUMNS
from scripts.predict import raw_output_directory


class PredictionOutputsTests(unittest.TestCase):
    def test_override_does_not_modify_model_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            models = root / 'models'
            models.mkdir()
            sentinel = models / 'test_image_probabilities.csv'
            sentinel.write_text('original')
            output = raw_output_directory(models, root / 'isolated/raw')
            self.assertEqual(output, root / 'isolated/raw')
            self.assertTrue(output.is_dir())
            self.assertEqual(sentinel.read_text(), 'original')

    def test_default_preserves_historical_location(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(raw_output_directory(directory), Path(directory))


class PredictionPreflightOrderingTests(unittest.TestCase):
    def test_later_fold_tta_mismatch_fails_before_input_scan_or_model(self):
        self._reject_before_inference(False)

    def test_invalid_thresholds_fail_before_input_scan_or_model(self):
        self._reject_before_inference(True)

    def _reject_before_inference(self, malformed_threshold):
        from scripts.predict import main
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            calibration = root / 'calibration.json'
            values = {'quality_alpha': .5, 'quality_rule': 'product',
                      'thresholds': dict.fromkeys(TARGET_COLUMNS, .5)}
            metadata = [{}, {'oof_tta_mode': 'foreground'}]
            if malformed_threshold:
                values['thresholds'].pop(TARGET_COLUMNS[0])
                metadata = [{}, {}]
            calibration.write_text(json.dumps(values))
            with patch('sys.argv', ['predict.py']), \
                 patch('scripts.predict.resolve_data_root', return_value=root), \
                 patch('scripts.predict.preflight_components',
                       return_value=([root/'fold_0.pt', root/'fold_1.pt'], [], calibration, metadata)), \
                 patch('scripts.predict.read_prediction_inputs') as scan, \
                 patch('scripts.predict.MultiViewNet') as model:
                with self.assertRaises(ValueError):
                    main()
                scan.assert_not_called()
                model.assert_not_called()
