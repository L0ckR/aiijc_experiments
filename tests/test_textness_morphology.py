import numpy as np
import torch
from scripts.screen_textness_morphology import mask_features, MorphologyHead


def test_empty_mask_and_aligned_components():
    empty = mask_features(np.zeros((96, 96), bool))
    assert empty.shape == (13,) and np.isfinite(empty).all()
    aligned = np.zeros((96, 96), bool)
    for x in (10, 30, 50):
        aligned[20:32, x:x + 5] = True
    scattered = np.zeros_like(aligned)
    for y, x in ((10, 10), (35, 30), (65, 50)):
        scattered[y:y + 12, x:x + 5] = True
    first, second = mask_features(aligned), mask_features(scattered)
    assert first[-1] == 1 and second[-1] == 0
    assert first[-2] == second[-2] == 1


def test_initial_residual_has_no_effect_and_learns():
    torch.manual_seed(42)
    model = MorphologyHead(16, 8, 52).eval()
    views, geometry = torch.randn(3, 6, 16), torch.randn(3, 8)
    a = model(views, geometry, torch.randn(3, 52))
    b = model(views, geometry, torch.zeros(3, 52))
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    a.sum().backward()
    assert model.morphology[-1].weight.grad.abs().sum() > 0
