import unittest

import torch

from scripts.paired_siglip_quality_screen import pair_loss


class PairLossTests(unittest.TestCase):
    def test_gradient_increases_good_and_decreases_bad(self):
        good = torch.tensor([-.4, .9], requires_grad=True)
        bad = torch.tensor([.5, -.2], requires_grad=True)
        pair_loss(good, bad).backward()
        self.assertTrue(torch.all(good.grad < 0))
        self.assertTrue(torch.all(bad.grad > 0))
        self.assertTrue(torch.allclose(good.grad, -bad.grad))

    def test_correct_ranking_has_lower_loss(self):
        self.assertLess(pair_loss(torch.tensor([2.]), torch.tensor([-2.])),
                        pair_loss(torch.tensor([-2.]), torch.tensor([2.])))

    def test_common_offset_does_not_change_ranking(self):
        a, b = torch.tensor([1., -2.]), torch.tensor([-2., .5])
        self.assertTrue(torch.allclose(pair_loss(a, b), pair_loss(a+17, b+17)))


if __name__ == '__main__':
    unittest.main()
