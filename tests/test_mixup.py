import unittest
import torch
from src.frozen_view_head import mixup_features

class MixupTest(unittest.TestCase):
    def test_shared_pairing_soft_labels_and_no_mutation(self):
        x=torch.tensor([0.,1.]).reshape(2,1,1).expand(2,6,4)
        g=torch.tensor([[0.],[1.]])
        y=g.clone();p=torch.tensor([1,0])
        a,b,c=mixup_features(x,g,y,.25,p)
        torch.testing.assert_close(a[:,0,0],torch.tensor([.75,.25]))
        torch.testing.assert_close(b,c)
        torch.testing.assert_close(b[:,0],a[:,0,0])
        torch.testing.assert_close(g,torch.tensor([[0.],[1.]]))
        with self.assertRaises(ValueError):mixup_features(x,g,y,-1,p)
