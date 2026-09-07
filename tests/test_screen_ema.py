import unittest
import torch
from scripts.screen_feature_ideas import make_ema


def check_ema_first_update_and_recurrence():
    model=torch.nn.Linear(2,1,bias=False)
    ema=make_ema(model,.9)
    with torch.no_grad():model.weight.fill_(2)
    ema.update_parameters(model)
    torch.testing.assert_close(ema.module.weight,torch.full_like(model.weight,2))
    with torch.no_grad():model.weight.fill_(4)
    ema.update_parameters(model)
    torch.testing.assert_close(ema.module.weight,torch.full_like(model.weight,2.2))
    torch.testing.assert_close(model.weight,torch.full_like(model.weight,4))
    assert make_ema(model,0) is None


class TestEMA(unittest.TestCase):
    def test_recurrence(self):
        check_ema_first_update_and_recurrence()

    def test_invalid_decay(self):
        for decay in [-.1,1.,float('nan')]:
            with self.subTest(decay=decay), self.assertRaises(ValueError):
                make_ema(torch.nn.Linear(2,1),decay)
