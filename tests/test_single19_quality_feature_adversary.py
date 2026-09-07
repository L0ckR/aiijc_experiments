import unittest,torch,copy
from src.frozen_view_head import FrozenViewHead,metric_label_weights
from src.single19_quality_feature_adversary import feature_delta,loss
class Tests(unittest.TestCase):
 def test_radius_bound(self):
  torch.manual_seed(1);grad=torch.randn(3,6,8);scale=torch.rand(8)+.1;delta=feature_delta(grad,scale,.05)
  self.assertTrue(torch.allclose((delta/scale).square().mean((1,2)).sqrt(),torch.full((3,),.05)))
  self.assertTrue(torch.equal(feature_delta(grad,scale,0),torch.zeros_like(grad)))
 def test_zero_matches_ordinary_gradients_and_dropout_rng(self):
  torch.set_num_threads(2);torch.manual_seed(42);a=FrozenViewHead(16,8,width=8);b=copy.deepcopy(a);x=torch.randn(4,6,16);g=torch.randn(4,8);y=torch.randint(0,2,(4,11)).float();pw=torch.ones(11);lw=metric_label_weights(y);before=torch.random.get_rng_state()
  ordinary=(torch.nn.functional.binary_cross_entropy_with_logits(a(x,g),y,pos_weight=pw,reduction='none')*lw).sum(1).mean();ordinary.backward();after=torch.random.get_rng_state();torch.random.set_rng_state(before)
  actual=loss(b,x,g,y,pw,lw,torch.ones(16),0);actual.backward()
  self.assertTrue(torch.equal(after,torch.random.get_rng_state()));self.assertTrue(torch.allclose(actual,ordinary,atol=1e-7,rtol=1e-6))
  for u,v in zip(a.parameters(),b.parameters()):self.assertTrue(torch.allclose(u.grad,v.grad,atol=1e-7,rtol=1e-5))
if __name__=='__main__':unittest.main()
