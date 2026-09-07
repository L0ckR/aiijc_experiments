import unittest

import torch

from src.normal_reflection import RandomForegroundNormalFlip
from scripts.finetune_dinov2 import cache_transform


class NormalReflectionTest(unittest.TestCase):
    def test_background_preserved_and_foreground_reflected(self):
        source = torch.tensor([[[255, 64]], [[255, 128]], [[255, 192]]], dtype=torch.uint8)
        expected = torch.tensor([[[191, 255]], [[128, 255]], [[192, 255]]], dtype=torch.uint8)
        actual = RandomForegroundNormalFlip(1)(source)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(RandomForegroundNormalFlip(1)(actual), source)
        self.assertEqual(source[0, 0, 1].item(), 64)

    def test_disable_and_invalid_input(self):
        source = torch.full((3, 4, 4), 255, dtype=torch.uint8)
        torch.testing.assert_close(RandomForegroundNormalFlip(0)(source), source)
        for probability in [-1, 1.1, float('nan')]:
            with self.assertRaises(ValueError):
                RandomForegroundNormalFlip(probability)
        with self.assertRaises(ValueError):
            RandomForegroundNormalFlip(1)(source.float())

    def test_shaded_cache_is_rejected(self):
        with self.assertRaises(ValueError):
            cache_transform({'size': 32, 'normal_shading': True}, normal_flip=True)
