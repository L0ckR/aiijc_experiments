import json
import unittest

from src.config import TARGET_COLUMNS
from src.inference_contract import validate_legacy_inference_contract


def calibration(**updates):
    value = {'thresholds': {label: 0.5 for label in TARGET_COLUMNS},
             'quality_alpha': 0.5, 'quality_rule': 'product',
             'image_tta_mode': 'foreground'}
    value.update(updates)
    return json.loads(json.dumps(value))


class InferenceContractTests(unittest.TestCase):
    def test_valid_image_and_ensemble_contracts(self):
        saved = [{'normal_flip_mode':'foreground','oof_tta_mode':'foreground'}]
        self.assertEqual(validate_legacy_inference_contract(calibration(), saved), 'foreground')
        c = calibration(image_weights={label: 0.25 for label in TARGET_COLUMNS})
        self.assertEqual(validate_legacy_inference_contract(c, saved, ensemble=True,
                                                            requested_tta='foreground'), 'foreground')

    def test_thresholds_are_complete_finite_numbers_without_clipping(self):
        saved = [{'oof_tta_mode':'legacy'}]
        c = calibration(image_tta_mode='legacy')
        c['thresholds'][TARGET_COLUMNS[0]] = 1.0000000000000002
        self.assertEqual(validate_legacy_inference_contract(c, saved), 'legacy')
        for bad in (True, '0.5', float('nan'), float('inf')):
            c = calibration(image_tta_mode='legacy');c['thresholds'][TARGET_COLUMNS[0]]=bad
            with self.assertRaises(ValueError):validate_legacy_inference_contract(c, saved)
        c = calibration(image_tta_mode='legacy');c['thresholds'].pop(TARGET_COLUMNS[0])
        with self.assertRaises(ValueError):validate_legacy_inference_contract(c, saved)

    def test_alpha_rule_weights_and_tta_fail_closed(self):
        saved = [{'normal_flip_mode':'foreground','oof_tta_mode':'foreground'}]
        for bad in (True, '0.5', -0.1, 1.1):
            with self.assertRaises(ValueError):
                validate_legacy_inference_contract(calibration(quality_alpha=bad), saved)
        with self.assertRaises(ValueError):
            validate_legacy_inference_contract(calibration(quality_rule='mean'), saved)
        with self.assertRaises(ValueError):
            validate_legacy_inference_contract(calibration(threshold_optimizer='unknown'), saved)
        c=calibration(image_weights={label:0.5 for label in TARGET_COLUMNS});c['image_weights'][TARGET_COLUMNS[0]]=False
        with self.assertRaises(ValueError):validate_legacy_inference_contract(c,saved,ensemble=True)
        with self.assertRaises(ValueError):
            validate_legacy_inference_contract(calibration(), [{'normal_flip_mode':'foreground'}])
        with self.assertRaises(ValueError):
            validate_legacy_inference_contract(calibration(), [{'normal_flip_mode':'invalid','oof_tta_mode':'foreground'}])
        with self.assertRaises(ValueError):
            validate_legacy_inference_contract(calibration(), saved, requested_tta='none')

    def test_legacy_absent_metadata_remains_supported(self):
        c=calibration(image_tta_mode='legacy')
        self.assertEqual(validate_legacy_inference_contract(c,[{}]),'legacy')


if __name__ == '__main__': unittest.main()
