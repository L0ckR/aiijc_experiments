import unittest

import torch
from torch import nn

from src.dense_topk_mil import DenseTopKLogitHead


def make_head():
    torch.manual_seed(123)
    return DenseTopKLogitHead(4, 3, 5).eval()


def test_foreground_mask_excludes_dominant_background_logit():
    model = make_head()
    model.norm = nn.Identity()
    with torch.no_grad():
        model.cell.weight.zero_()
        model.cell.bias.zero_()
        model.cell.weight[0, 0] = 1.0
    views, geometry = torch.zeros(1, 6, 4), torch.zeros(1, 3)
    dense, occupancy = torch.zeros(1, 6, 64, 5), torch.zeros(1, 6, 64)
    dense[:, :, :, 0] = 1000.0  # Must be invisible because occupancy is zero.
    dense[0, 0, :8, 0] = torch.arange(1, 9, dtype=torch.float32)
    occupancy[0, 0, :8] = 1.0
    with torch.no_grad():
        local = model(views, geometry, dense, occupancy) - model.global_head(views, geometry)
    assert torch.allclose(local[0, 0], torch.tensor(4.5))


def test_fewer_than_topk_and_empty_foregrounds_stay_finite():
    model = make_head()
    views, geometry = torch.zeros(2, 6, 4), torch.zeros(2, 3)
    dense, occupancy = torch.randn(2, 6, 64, 5), torch.zeros(2, 6, 64)
    occupancy[0, 0, :3] = 1.0
    with torch.no_grad():
        output = model(views, geometry, dense, occupancy)
    assert torch.isfinite(output).all()


def test_zero_initialized_residual_equals_global_and_receives_gradient():
    model = make_head()
    views, geometry = torch.randn(2, 6, 4), torch.randn(2, 3)
    dense, occupancy = torch.randn(2, 6, 64, 5), torch.ones(2, 6, 64)
    with torch.no_grad():
        assert torch.allclose(model(views, geometry, dense, occupancy), model.global_head(views, geometry))
    model.train()
    model(views, geometry, dense, occupancy).sum().backward()
    assert model.cell.weight.grad is not None
    assert model.cell.weight.grad.abs().sum() > 0


def load_tests(loader, tests, pattern):
    torch.set_num_threads(1)
    return unittest.TestSuite(
        unittest.FunctionTestCase(test)
        for test in (
            test_foreground_mask_excludes_dominant_background_logit,
            test_fewer_than_topk_and_empty_foregrounds_stay_finite,
            test_zero_initialized_residual_equals_global_and_receives_gradient,
        )
    )


if __name__ == "__main__":
    unittest.main()
