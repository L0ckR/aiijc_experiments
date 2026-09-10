import unittest
import torch
from src.frozen_view_head_v2 import FrozenViewHeadV2
from src.shaded_siglip_kd_residual_head import ShadedSiglipKDResidualHead

class TestHead(unittest.TestCase):
    def test_zero_matches_base_and_preserves_rng(self):
        torch.manual_seed(42); base=FrozenViewHeadV2(2304,766,targets=11,width=256).train(); state=torch.get_rng_state().clone()
        torch.manual_seed(42); model=ShadedSiglipKDResidualHead().train(); self.assertTrue(torch.equal(state,torch.get_rng_state()))
        model.base.load_state_dict(base.state_dict()); v=torch.randn(2,6,2304); g=torch.randn(2,766); s=torch.randn(2,6,2048)
        torch.manual_seed(77); expected=base(v,g); torch.manual_seed(77); self.assertTrue(torch.equal(expected,model(v,g,s,False)))
        torch.manual_seed(77); self.assertTrue(torch.equal(expected,model(v,g,s,True)))
    def test_enabled_branch_learns_and_reaches_projection(self):
        torch.manual_seed(1); model=ShadedSiglipKDResidualHead().eval();v=torch.randn(2,6,2304);g=torch.randn(2,766);s=torch.randn(2,6,2048);opt=torch.optim.AdamW(model.parameters(),lr=.01)
        before=model(v,g,s,True).detach().clone(); out_before=model.shaded_output.weight.detach().clone()
        model(v,g,s,True).square().mean().backward(); opt.step(); opt.zero_grad(set_to_none=True)
        self.assertFalse(torch.equal(out_before,model.shaded_output.weight)); self.assertFalse(torch.equal(before,model(v,g,s,True)))
        model(v,g,s,True).square().mean().backward(); self.assertIsNotNone(model.shaded_project[0].weight.grad)
    def test_zero_optimizer_step_matches_base_and_keeps_branch_grad_none(self):
        torch.manual_seed(9); base=FrozenViewHeadV2(2304,766,targets=11,width=256).train(); initial={k:v.clone() for k,v in base.state_dict().items()}
        torch.manual_seed(9); wrapped=ShadedSiglipKDResidualHead().train(); wrapped.base.load_state_dict(initial)
        v=torch.randn(2,6,2304);g=torch.randn(2,766);s=torch.randn(2,6,2048);target=torch.zeros(2,11)
        a=torch.optim.AdamW(base.parameters(),lr=.001,weight_decay=.01);b=torch.optim.AdamW(wrapped.parameters(),lr=.001,weight_decay=.01)
        torch.manual_seed(99); loss=torch.nn.functional.binary_cross_entropy_with_logits(base(v,g),target);a.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(base.parameters(),5.,error_if_nonfinite=True);a.step()
        torch.manual_seed(99); loss=torch.nn.functional.binary_cross_entropy_with_logits(wrapped(v,g,s,False),target);b.zero_grad();loss.backward();self.assertIsNone(wrapped.shaded_project[0].weight.grad);self.assertIsNone(wrapped.shaded_output.weight.grad);torch.nn.utils.clip_grad_norm_(wrapped.parameters(),5.,error_if_nonfinite=True);b.step()
        for x,y in zip(base.parameters(),wrapped.base.parameters()): self.assertTrue(torch.equal(x,y))
if __name__=='__main__': unittest.main()
