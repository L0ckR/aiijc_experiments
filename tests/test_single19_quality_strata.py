import unittest
import torch
from src.single19_quality_strata import quality_strata_weights,apply_quality_weights,HARD_COLUMNS

class QualityStrataTests(unittest.TestCase):
 def targets(self):
  y=torch.zeros(5,11);y[0,HARD_COLUMNS[0]]=1;y[1,HARD_COLUMNS[1]]=1;y[3,-1]=1;y[4,-1]=1;y[4,HARD_COLUMNS[2]]=1
  return y
 def test_factor_one_exact_loss_and_gradient_control(self):
  y=self.targets();w,_=quality_strata_weights(y);torch.testing.assert_close(w,torch.ones(5),rtol=0,atol=0)
  x=torch.randn(5,11,requires_grad=True);e=torch.nn.functional.binary_cross_entropy_with_logits(x,y,reduction='none')
  a=e.mean();b=apply_quality_weights(e,w).mean();torch.testing.assert_close(a,b,rtol=0,atol=0)
  ga=torch.autograd.grad(a,x,retain_graph=True)[0];gb=torch.autograd.grad(b,x)[0];torch.testing.assert_close(ga,gb,rtol=0,atol=0)
 def test_negative_mean_normalization_and_positive_budget(self):
  y=self.targets();w,m=quality_strata_weights(y,2);torch.testing.assert_close(w,torch.tensor([1.2,1.2,.6,1.,1.]))
  self.assertAlmostEqual(w[:3].sum().item(),3.,places=6);self.assertEqual(m['hard_negative_rows'],2);self.assertEqual(m['negative_rows'],3)
  e=torch.arange(55.).reshape(5,11);modified=apply_quality_weights(e,w);torch.testing.assert_close(modified[:,:10],e[:,:10],rtol=0,atol=0)
  torch.testing.assert_close(modified[3:,-1],e[3:,-1],rtol=0,atol=0)
 def test_training_population_not_batch_or_evaluation_normalization(self):
  train=self.targets();weights,stats=quality_strata_weights(train,2)
  heldout=torch.ones(17,11);heldout.zero_() # Neither held-out labels nor their prevalence enter this API.
  repeated,after=quality_strata_weights(train,2);torch.testing.assert_close(weights,repeated,rtol=0,atol=0);self.assertEqual(stats,after)
  batches=[torch.tensor([0,3]),torch.tensor([1,2,4])]
  self.assertAlmostEqual(sum(weights[ix][train[ix,-1]==0].sum().item() for ix in batches),3.,places=6)
  self.assertNotEqual(float(weights[batches[0]][0]),1.) # No per-batch renormalization.
 def test_empty_strata_and_invalid_factor(self):
  y=torch.zeros(3,11);y[:,-1]=1;w,_=quality_strata_weights(y,2);torch.testing.assert_close(w,torch.ones(3))
  y[:,-1]=0;y[:,HARD_COLUMNS[0]]=1;w,_=quality_strata_weights(y,2);torch.testing.assert_close(w,torch.ones(3))
  for f in [0,-1,float('nan'),float('inf')]:
   with self.assertRaises(ValueError):quality_strata_weights(y,f)
