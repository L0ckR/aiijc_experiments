import json
import unittest
from unittest.mock import patch

import torch

from src.data import (IMAGENET_MEAN, IMAGENET_STD, build_transform,
                      flip_normalized_normal_maps)
from src.normal_reflection import RandomForegroundNormalFlip
from src.reflection_protocol import resolve_tta_mode


def normalize(pixels):
    shape = (1,) * (pixels.ndim - 3) + (3, 1, 1)
    mean = torch.tensor(IMAGENET_MEAN).reshape(shape)
    std = torch.tensor(IMAGENET_STD).reshape(shape)
    return (pixels.float() / 255 - mean) / std


class ReflectionProtocolTests(unittest.TestCase):
    def setUp(self):
        self.pixels = torch.tensor([[[255, 64, 245], [255, 128, 244]],
                                    [[255, 128, 245], [255, 128, 245]],
                                    [[255, 192, 245], [255, 255, 245]]], dtype=torch.uint8)

    def test_normalized_foreground_tta_matches_uint8_training(self):
        expected = normalize(RandomForegroundNormalFlip(1)(self.pixels))
        value = normalize(self.pixels).repeat(2, 6, 1, 1, 1)
        actual = flip_normalized_normal_maps(value, 'foreground')
        torch.testing.assert_close(actual, expected.repeat(2, 6, 1, 1, 1), atol=5e-7, rtol=0)
        torch.testing.assert_close(value, normalize(self.pixels).repeat(2, 6, 1, 1, 1))

    def test_white_background_stays_white(self):
        source = normalize(torch.full((1, 6, 3, 4, 4), 255, dtype=torch.uint8))
        torch.testing.assert_close(flip_normalized_normal_maps(source, 'foreground'), source, atol=0, rtol=0)
        self.assertFalse(torch.equal(flip_normalized_normal_maps(source, 'legacy'), source))

    def test_legacy_and_none_replay(self):
        source = normalize(self.pixels).repeat(1, 6, 1, 1, 1)
        expected = source.flip(-1).clone()
        expected[:, :, 0] = (1 - 2 * IMAGENET_MEAN[0]) / IMAGENET_STD[0] - expected[:, :, 0]
        torch.testing.assert_close(flip_normalized_normal_maps(source), expected, atol=0, rtol=0)
        torch.testing.assert_close(flip_normalized_normal_maps(source, 'none'), source, atol=0, rtol=0)

    def test_training_transform_mode_is_explicit(self):
        square = self.pixels[:, :, :2]
        with patch('torch.rand', return_value=torch.tensor(0.0)):
            actual = build_transform(2, True, 'foreground')(square)
        expected = normalize(RandomForegroundNormalFlip(1)(square))
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(build_transform(2, True, 'none')(square), normalize(square))

    def test_calibration_and_checkpoint_must_match(self):
        self.assertEqual(resolve_tta_mode({}, [{}, {}]), 'legacy')
        for mode in ('foreground', 'legacy', 'none'):
            calibration = json.loads(json.dumps({'image_tta_mode': mode}))
            self.assertEqual(resolve_tta_mode(calibration, [{'oof_tta_mode': mode}], mode), mode)
        with self.assertRaises(ValueError):
            resolve_tta_mode({}, [{}], 'none')
        with self.assertRaises(ValueError):
            resolve_tta_mode({'image_tta_mode': 'foreground'}, [{}])
        with self.assertRaises(ValueError):
            resolve_tta_mode({'image_tta_mode': 'invalid'}, [])

    def test_train_predict_inference_use_the_same_reflection(self):
        from scripts.train import infer as training_infer
        from scripts.predict import infer as prediction_infer

        class ColorModel(torch.nn.Module):
            def forward(self, images, geometry):
                return images[:, :, 0].mean((1, 2, 3))[:, None].repeat(1, 11)

        batches = [{'images': normalize(self.pixels).repeat(2, 6, 1, 1, 1),
                    'geometry': torch.zeros(2, 1)}]
        for mode in ('foreground', 'none', 'legacy'):
            first = training_infer(ColorModel(), batches, 'cpu', True, mode)
            second = prediction_infer(ColorModel(), batches, 'cpu', True, mode)
            self.assertTrue((first == second).all())


if __name__ == '__main__':
    unittest.main()
