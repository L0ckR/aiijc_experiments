import unittest
import torch
from src.component_context_head import ComponentContextHead


class ComponentContextTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        torch.set_num_threads(2)
        self.model = ComponentContextHead(image_dim=16, geometry_dim=7, width=16).eval()
        self.inputs = [torch.randn(2, 6, 16), torch.randn(2, 9, 16), torch.randn(2, 7),
                       torch.randn(2, 9, 15), torch.zeros(2, 9, dtype=torch.bool), torch.zeros(2, 9, dtype=torch.bool)]
        self.inputs[4][0, :3] = True
        self.inputs[5][0, :2] = True

    def test_padding_and_unobservable_visual_content_cannot_change_answer(self):
        a = self.model(*self.inputs)
        changed = [v.clone() for v in self.inputs]
        changed[1][~changed[5]] = 10000
        changed[3][~changed[4]] = -10000
        b = self.model(*changed)
        torch.testing.assert_close(a, b, atol=0, rtol=0)
        self.assertTrue(torch.isfinite(a).all())

    def test_joint_component_permutation_preserves_answer(self):
        order = torch.tensor([8, 3, 0, 6, 2, 5, 1, 7, 4])
        changed = [v.clone() for v in self.inputs]
        for j in [1, 3, 4, 5]:
            changed[j] = changed[j][:, order]
        torch.testing.assert_close(self.model(*self.inputs), self.model(*changed), atol=1e-6, rtol=1e-6)


if __name__ == '__main__':
    unittest.main()
