import unittest
import torch
from src.frozen_view_head import FrozenViewHead
from src.single19_view_mil_aux import ViewMILAux, mil_loss

class MILTest(unittest.TestCase):
    def test_zero_matches_original_optimizer_and_rng(self):
        torch.set_num_threads(2)
        torch.manual_seed(42); base=FrozenViewHead(12,8); expected=torch.get_rng_state()
        torch.manual_seed(42); aux=ViewMILAux(12,8)
        self.assertTrue(torch.equal(expected,torch.get_rng_state()))
        for k,v in base.state_dict().items():self.assertTrue(torch.equal(v,aux.state_dict()[k]))
        x=torch.randn(4,6,12);g=torch.randn(4,8);y=torch.rand(4,11);state=torch.get_rng_state()
        a=torch.optim.AdamW(base.parameters(),lr=.001);b=torch.optim.AdamW(aux.parameters(),lr=.001)
        a.zero_grad();p=base(x,g);torch.nn.functional.binary_cross_entropy_with_logits(p,y).backward();a.step();after=torch.get_rng_state()
        torch.set_rng_state(state);b.zero_grad();q,z=aux(x,g,True)
        (torch.nn.functional.binary_cross_entropy_with_logits(q,y)+0*mil_loss(z,y[:,:10],torch.ones(10),torch.ones(10))).backward();b.step()
        self.assertTrue(torch.equal(p,q));self.assertTrue(torch.equal(after,torch.get_rng_state()))
        for k,v in base.state_dict().items():self.assertTrue(torch.equal(v,aux.state_dict()[k]),k)
    def test_bag_permutation_and_geometry_exclusion(self):
        m=ViewMILAux(12,8).eval();x=torch.randn(4,6,12);g=torch.randn(4,8)
        _,p=m(x,g,True);_,q=m(x.flip(1),g+10,True)
        torch.testing.assert_close(p,q)
        p.sum().backward();self.assertGreater(float(m.project[1].weight.grad.norm()),0)
        self.assertIsNone(m.geometry[1].weight.grad)
    def test_uniform_tokens_lme_identity_and_no_quality(self):
        m=ViewMILAux(12,8).eval();x=torch.randn(4,1,12).expand(-1,6,-1)
        _,bag=m(x,torch.randn(4,8),True)
        torch.testing.assert_close(bag,m.mil_head(m.project(x))[:,0])
        self.assertEqual(bag.shape,(4,10))
if __name__=='__main__':unittest.main()
