import unittest
import torch
from src.dgcnn_encoder import DGCNNEncoder,DGCNNMultilabel,graph_features


class DGCNNTest(unittest.TestCase):
    def test_cpu_shape_and_permutation(self):
        torch.set_num_threads(2);torch.manual_seed(42)
        m=DGCNNEncoder().eval();x=torch.randn(1,3,64)
        with torch.inference_mode():
            a=m.encode(x);b=m.encode(x[:,:,torch.randperm(64)])
        self.assertEqual(a.shape,(1,2048))
        torch.testing.assert_close(a,b,atol=1e-5,rtol=1e-5)
        self.assertTrue(torch.isfinite(a).all())

    def test_graph_center_and_relative_coordinates(self):
        x=torch.tensor([[[0.,1.,3.]]])
        f=graph_features(x,k=2)
        self.assertEqual(f.shape,(1,2,3,2))
        torch.testing.assert_close(f[:,1,:,0],x[:,0])
        torch.testing.assert_close(f[:,0,:,0],torch.zeros(1,3))
        with self.assertRaises(ValueError):graph_features(x,k=4)

    def test_multilabel_head_has_eleven_finite_logits_and_backpropagates(self):
        torch.manual_seed(42)
        model=DGCNNMultilabel().train()
        logits=model(torch.randn(2,3,64))
        self.assertEqual(logits.shape,(2,11))
        self.assertTrue(torch.isfinite(logits).all())
        logits.mean().backward()
        self.assertIsNotNone(model.encoder.conv1[0].weight.grad)
