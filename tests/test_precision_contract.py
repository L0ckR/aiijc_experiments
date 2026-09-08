import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import torch

from scripts.calibrate import copy_image_inference_contract
from src.config import TARGET_COLUMNS
from src.inference_preflight import preflight_components
from src.precision_contract import (
    apply_precision_contract, resolve_precision_contract,
    training_precision_contract, validate_precision_contract,
)


class PrecisionContractTests(unittest.TestCase):
    def test_declared_contract_survives_calibration(self):
        saved = {'precision_contract': training_precision_contract(), 'image_tta_mode': 'none'}
        ensemble = {}
        copy_image_inference_contract(saved, ensemble)
        actual, source = resolve_precision_contract(ensemble, [saved, saved])
        self.assertEqual(actual, saved['precision_contract'])
        self.assertEqual(source, 'declared')
        self.assertEqual(ensemble['image_tta_mode'], 'none')
        self.assertIsNot(ensemble['precision_contract'], saved['precision_contract'])

    def test_missing_or_conflicting_declarations_fail(self):
        true = {'precision_contract': training_precision_contract()}
        false = {'precision_contract': {**training_precision_contract(), 'matmul_allow_tf32': False}}
        for calibration, checkpoints in [(true, [{}]), ({}, [true]), (true, [true, false]), (true, [])]:
            with self.subTest(calibration=calibration, checkpoints=checkpoints), self.assertRaises(ValueError):
                resolve_precision_contract(calibration, checkpoints)

    def test_malformed_contracts_fail_closed(self):
        good = training_precision_contract()
        for bad in (None, {}, {**good, 'extra': False}, {**good, 'schema_version': True},
                    {**good, 'schema_version': 2}, {**good, 'cudnn_allow_tf32': 1}):
            with self.subTest(contract=bad), self.assertRaises(ValueError):
                validate_precision_contract(bad)

    def test_legacy_defaults_and_explicit_fp32_replay(self):
        actual, source = resolve_precision_contract({}, [{}, {}])
        self.assertEqual(actual, training_precision_contract())
        self.assertEqual(source, 'legacy_training_assumed')
        fp32, source = resolve_precision_contract({}, [{}], disable_tf32=True)
        self.assertFalse(fp32['matmul_allow_tf32'])
        self.assertFalse(fp32['cudnn_allow_tf32'])
        self.assertEqual(source, 'legacy_cli_override')
        with self.assertRaises(ValueError):
            resolve_precision_contract({'precision_contract': actual}, [{'precision_contract': actual}], disable_tf32=True)
        actual_fp32, source = resolve_precision_contract(
            {'precision_contract': fp32}, [{'precision_contract': fp32}], disable_tf32=True)
        self.assertEqual(actual_fp32, fp32)
        self.assertEqual(source, 'declared')

    def test_backend_application_overrides_process_defaults(self):
        original = {'schema_version': 1,
                    'matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
                    'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
                    'cudnn_deterministic': torch.backends.cudnn.deterministic,
                    'cudnn_benchmark': torch.backends.cudnn.benchmark}
        try:
            for value in (False, True):
                contract = {key: (1 if key == 'schema_version' else value) for key in original}
                apply_precision_contract(contract)
                self.assertEqual(torch.backends.cuda.matmul.allow_tf32, value)
                self.assertEqual(torch.backends.cudnn.allow_tf32, value)
                self.assertEqual(torch.backends.cudnn.deterministic, value)
                self.assertEqual(torch.backends.cudnn.benchmark, value)
        finally:
            apply_precision_contract(original)

    def test_preflight_propagates_precision_and_accepts_declared_historical_folds(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pd.DataFrame({'item_id': ['a', 'b'], 'fold': [0, 1]}).to_csv(root/'folds.csv', index=False)
            contract = training_precision_contract()
            for fold in range(2):
                torch.save({'fold': fold, 'columns': TARGET_COLUMNS, 'precision_contract': contract}, root/f'fold_{fold}.pt')
                cat_dir = root/'catboost'/f'fold_{fold}'
                cat_dir.mkdir(parents=True)
                for label in TARGET_COLUMNS:
                    (cat_dir/(label.removeprefix('OUTPUT:')+'.cbm')).write_bytes(b'fixture')
            (root/'ensemble.json').write_text('{}')
            (root/'catboost.json').write_text('{}')
            _, cat_dirs, _, metadata = preflight_components(root, include_checkpoint_metadata=True)
            self.assertEqual(len(cat_dirs), 2)
            self.assertEqual(metadata, [{'precision_contract': contract}]*2)
            (root/'folds.csv').unlink()
            with self.assertRaises(ValueError):
                preflight_components(root)

    def test_precision_conflict_fails_before_input_scan(self):
        from scripts.predict import main
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            calibration = root/'calibration.json'
            calibration.write_text(json.dumps({'thresholds': dict.fromkeys(TARGET_COLUMNS, .5),
                'quality_alpha': .5, 'quality_rule': 'product',
                'precision_contract': training_precision_contract()}))
            with patch('sys.argv', ['predict.py']), \
                 patch('scripts.predict.resolve_data_root', return_value=root), \
                 patch('scripts.predict.preflight_components', return_value=([root/'fold_0.pt'], [], calibration, [{}])), \
                 patch('scripts.predict.read_prediction_inputs') as scan, \
                 patch('scripts.predict.MultiViewNet') as model:
                with self.assertRaises(ValueError):
                    main()
                scan.assert_not_called()
                model.assert_not_called()


if __name__ == '__main__':
    unittest.main()
