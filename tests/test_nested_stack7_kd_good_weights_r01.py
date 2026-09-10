import unittest
import numpy as np
import torch
from scripts.train_nested_stack7_kd_good_weights_r01 import hard_good_weights, weighted_kd_loss, validate_historical_reference
from scripts.train_nested_stack7_distill_r01 import loss_for_arm

class HardGoodWeightTests(unittest.TestCase):
    def test_preserves_positive_coefficient_sum_and_leaves_bad_unit(self):
        y=np.zeros((6,11),np.int8);y[:4,10]=1
        t=np.full((6,11),.5,np.float32);t[:1,10]=.2
        w,record=hard_good_weights(y,t)
        self.assertEqual(record['teacher_hard_good_rows'],1)
        self.assertAlmostEqual(float(w[y[:,10]==1].sum()),4.)
        self.assertTrue(np.all(w[y[:,10]==0]==1))
        self.assertAlmostEqual(float(w[0]),2.)

    def test_rejects_hard_group_at_or_above_half_of_good(self):
        y=np.zeros((4,11),np.int8);y[:2,10]=1
        t=np.full((4,11),.5,np.float32);t[:1,10]=.2
        with self.assertRaises(ValueError): hard_good_weights(y,t)

    def test_unit_weights_reproduce_original_kd_reduction(self):
        torch.manual_seed(7); logits=torch.randn((3,11)); y=torch.randint(0,2,(3,11)).float();teacher=torch.rand((3,11));pos=torch.linspace(.75,2.,11)
        reference=torch.nn.BCEWithLogitsLoss(pos_weight=pos)
        got=weighted_kd_loss(logits,y,teacher,pos,torch.ones(3))
        expected=loss_for_arm(logits,y,teacher,reference,'stack7_kd',2.0)
        torch.testing.assert_close(got,expected,rtol=1e-6,atol=1e-6)

    def test_historical_lineage_rejects_nonhard_reference_before_use(self):
        with self.assertRaises(ValueError):
            validate_historical_reference({'arm':'stack7_kd','outer':0,'seed':42},{},__import__('pathlib').Path('x'),__import__('pathlib').Path('i'),__import__('pathlib').Path('o'),'h',['a'],['b'],['c'],42,'cfg','teacher')

    def test_weighted_loss_keeps_defect_and_soft_tensors_finite(self):
        logits=torch.zeros((2,11),requires_grad=True); y=torch.zeros((2,11));y[0,10]=1;teacher=torch.full((2,11),.5)
        value=weighted_kd_loss(logits,y,teacher,torch.ones(11),torch.tensor([2.,1.]))
        self.assertTrue(torch.isfinite(value));value.backward();self.assertTrue(torch.isfinite(logits.grad).all())

if __name__=='__main__': unittest.main()
