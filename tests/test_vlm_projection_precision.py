import unittest

import torch

from scripts.vlm_projection_precision import paired_projection


class BinaryProjectionPrecisionTest(unittest.TestCase):
    def test_fp32_preserves_small_margins_lost_after_bf16_matmul(self):
        hidden = torch.tensor([[1000, x / 100] for x in range(1, 9)], dtype=torch.bfloat16)
        weight = torch.tensor([[1, 0], [1, 1]], dtype=torch.bfloat16)
        old, new = paired_projection(hidden, weight)
        reference = torch.sigmoid(hidden.double() @ (weight[1] - weight[0]).double())
        self.assertEqual(len(old.unique()), 1)
        self.assertEqual(len(new.unique()), len(hidden))
        torch.testing.assert_close(new.double(), reference, atol=2e-5, rtol=0)

    def test_projection_rejects_nonbinary_vocabulary_rows(self):
        with self.assertRaises(ValueError):
            paired_projection(torch.ones(3, 4), torch.ones(3, 4))
