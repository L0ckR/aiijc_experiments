import unittest
import torch
from src.training_contracts import accumulation_weight,microbatch_sizes,OptimizerUpdateAudit
from src.frozen_view_head_v2 import FrozenViewHeadV2

class TrainingContracts(unittest.TestCase):
    def test_gradient_matches_true_window_mean(self):
        for rows,batch,acc in [(5,4,2),(8,4,2),(9,4,2),(1,4,2),(7,4,3),(11,3,2)]:
            x=torch.linspace(-2,3,rows,dtype=torch.float64);y=(x>0).double();sizes=microbatch_sizes(rows,batch)
            for first in range(0,len(sizes),acc):
                offset=sum(sizes[:first]);n=sum(sizes[first:first+acc]);w=torch.tensor(.31,dtype=torch.float64,requires_grad=True)
                torch.nn.functional.binary_cross_entropy_with_logits(w*x[offset:offset+n],y[offset:offset+n]).backward();reference=w.grad.clone()
                w=torch.tensor(.31,dtype=torch.float64,requires_grad=True)
                for step in range(first,min(first+acc,len(sizes))):
                    off=sum(sizes[:step]);end=off+sizes[step]
                    loss=torch.nn.functional.binary_cross_entropy_with_logits(w*x[off:end],y[off:end])
                    (loss*accumulation_weight(step,sizes,acc)).backward()
                torch.testing.assert_close(w.grad,reference,rtol=1e-12,atol=1e-12)

    def test_all_skipped_rejected_and_growth_success(self):
        audit=OptimizerUpdateAudit();audit.record_scaler(1024,512)
        with self.assertRaises(RuntimeError):audit.require_success()
        audit.record_scaler(512,512);audit.record_scaler(512,1024);audit.require_success(2)
        self.assertEqual(audit.as_dict(),{'successful':2,'skipped':1})

    def test_count_request_fails_explicitly_normal_output_unchanged(self):
        from src.frozen_view_head import FrozenViewHead
        torch.manual_seed(42);old=FrozenViewHead(4,3,width=8).eval();new=FrozenViewHeadV2(4,3,width=8).eval();new.load_state_dict(old.state_dict())
        x=torch.randn(2,6,4);g=torch.randn(2,3)
        torch.testing.assert_close(old(x,g),new(x,g),rtol=0,atol=0)
        with self.assertRaisesRegex(ValueError,'no trained count head'):new(x,g,return_count=True)

if __name__=='__main__':unittest.main()
