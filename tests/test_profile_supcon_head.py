import math
import unittest
import torch
from src.profile_supcon_head import ProfileSupConHead, exact_profile_supcon

class ProfileSupConTests(unittest.TestCase):
    def test_logits_expose_exact_frozen_base_train_and_eval(self):
        m=ProfileSupConHead(image_dim=8, geometry_dim=3, width=4)
        v=torch.randn(3,6,8); g=torch.randn(3,3)
        for training in (False, True):
            m.train(training); torch.manual_seed(123); expected=m.base(v,g)
            torch.manual_seed(123); actual,_=m.forward_with_hidden(v,g)
            self.assertTrue(torch.equal(actual,expected))

    def test_profile_mask_keeps_counterpart_and_excludes_self(self):
        z=torch.tensor([[1.,0.],[0.,1.],[1.,0.],[0.,1.]], requires_grad=True)
        # view order: object A,B,A,B. Counterparts share profiles.
        p=torch.tensor([[1,0],[0,1],[1,0],[0,1]])
        loss=exact_profile_supcon(z,p,temperature=.5,base_temperature=.5)
        expected=math.log(math.exp(2.)+2.)-2.
        self.assertAlmostEqual(loss.item(),expected,places=6)
        unequal=exact_profile_supcon(z,p,temperature=.5,base_temperature=1.)
        self.assertAlmostEqual(unequal.item(), expected*.5, places=6)
        loss.backward(); self.assertTrue(torch.isfinite(z.grad).all()); self.assertGreater(z.grad.abs().sum().item(),0.)

    def test_two_view_profile_loss_is_finite_and_reaches_hidden(self):
        m=ProfileSupConHead(image_dim=8,geometry_dim=3,width=4); m.train()
        v=torch.randn(2,6,8); g=torch.randn(2,3); y=torch.tensor([[0,1],[1,0]])
        _,a=m.forward_with_hidden(v,g); _,b=m.forward_with_hidden(v,g)
        loss=exact_profile_supcon(torch.cat([a,b]),torch.cat([y,y])); loss.backward()
        self.assertTrue(torch.isfinite(loss)); self.assertGreater(m.base.global_head[2].weight.grad.abs().sum().item(),0.)

if __name__ == '__main__': unittest.main()
