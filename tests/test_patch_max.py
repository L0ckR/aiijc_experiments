import unittest
from types import SimpleNamespace
import torch
from scripts.extract_dinov2_views import view_descriptor


class PatchMaxTest(unittest.TestCase):
    def test_excludes_prefix_and_preserves_cls(self):
        tokens=torch.tensor([[[100.,200.],[300.,400.],[1.,5.],[3.,2.]]])
        m=SimpleNamespace(num_prefix_tokens=2)
        torch.testing.assert_close(view_descriptor(m,tokens,'max'),torch.tensor([[100.,200.,3.,5.]]))
        torch.testing.assert_close(view_descriptor(m,tokens,'mean'),torch.tensor([[100.,200.,2.,3.5]]))
