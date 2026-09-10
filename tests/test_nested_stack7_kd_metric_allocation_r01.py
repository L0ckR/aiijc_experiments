import unittest
import numpy as np
import torch
from scripts.train_nested_stack7_kd_metric_allocation_r01 import metric_allocation, weighted_kd_loss
from src.config import TARGET_COLUMNS

class TestMetricAllocation(unittest.TestCase):
    def setUp(self):
        self.y=np.array([[1,0,0,0,0,0,0,0,0,0,1],[0,1,0,0,0,0,0,0,0,0,0],[0,0,1,0,0,0,0,0,0,0,1],[0,0,0,1,1,1,1,1,1,1,0]],dtype=np.int8)
        self.t=np.full(self.y.shape,.4,dtype=np.float32)
    def test_quality_half_and_defect_support_half(self):
        w,record=metric_allocation(self.y,self.t)
        support=self.y[:,:10].sum(0)
        self.assertEqual(TARGET_COLUMNS[-1],'OUTPUT:quality'); self.assertEqual(w.shape,(11,)); self.assertAlmostEqual(float(w[10]),.5,places=7); self.assertAlmostEqual(float(w[:10].sum()),.5,places=7)
        self.assertTrue(np.allclose(w[:10],.5*support/support.sum())); self.assertAlmostEqual(float(w[0]),float(.5*support[0]/support.sum()),places=7); self.assertEqual(record['quality_weight'],.5)
    def test_hard_and_soft_use_same_allocation_and_gradient(self):
        w,_=metric_allocation(self.y,self.t); logits=torch.tensor([[.2,-.3,.7,-.1,.1,.2,.3,.4,.5,.6,.7]],requires_grad=True); hard=torch.tensor(self.y[:1],dtype=torch.float32); teacher=torch.tensor(self.t[:1]); pos=torch.linspace(.8,1.8,11); alloc=torch.tensor(w)
        got=weighted_kd_loss(logits,hard,teacher,pos,alloc); h=torch.nn.functional.binary_cross_entropy_with_logits(logits,hard,pos_weight=pos,reduction='none'); soft=torch.nn.functional.binary_cross_entropy_with_logits(logits/2,teacher,reduction='none'); expected=.5*(h*alloc).sum(1).mean()+.5*4*(soft*alloc).sum(1).mean()
        self.assertTrue(torch.allclose(got,expected)); expected_grad=torch.autograd.grad(expected,logits,retain_graph=True)[0]; got.backward(); self.assertTrue(torch.allclose(logits.grad,expected_grad)); self.assertTrue(torch.isfinite(logits.grad).all())
    def test_malformed_targets_rejected_before_cast(self):
        bad=self.y.astype(float);bad[0,0]=.5
        with self.assertRaises(ValueError): metric_allocation(bad,self.t)
        with self.assertRaises(ValueError): metric_allocation(self.y,self.t[:,:10])
if __name__=='__main__': unittest.main()
