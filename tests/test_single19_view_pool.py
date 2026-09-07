import unittest
import torch
from src.frozen_view_head import FrozenViewHead
from src.single19_view_pool import ViewCovarianceHead

class ViewPoolTests(unittest.TestCase):
    def test_initial_logits_and_rng_match_base_and_control(self):
        torch.set_num_threads(2)
        x=torch.randn(3,6,12);g=torch.randn(3,5)
        torch.manual_seed(42);base=FrozenViewHead(12,5);rng=torch.get_rng_state().clone()
        torch.manual_seed(42);candidate=ViewCovarianceHead(12,5);self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        torch.manual_seed(42);control=ViewCovarianceHead(12,5,zero_covariance=True)
        for a,b in zip(candidate.parameters(),control.parameters()):self.assertTrue(torch.equal(a,b))
        outputs=[];states=[]
        for model in (base,control,candidate):
            torch.manual_seed(87);outputs.append(model(x,g));states.append(torch.get_rng_state())
        for result,state in zip(outputs[1:],states[1:]):
            torch.testing.assert_close(result,outputs[0],rtol=0,atol=0);self.assertTrue(torch.equal(state,states[0]))
    def test_covariance_permutation_invariant_and_receives_gradient(self):
        model=ViewCovarianceHead(12,5);model.eval();x=torch.randn(3,6,12);g=torch.randn(3,5)
        a=model.covariance_features(x);b=model.covariance_features(x[:,[5,2,1,0,3,4]])
        torch.testing.assert_close(a,b)
        with torch.no_grad():model.cov_output.weight.fill_(.01);model.cov_output.weight[0,0]=.5
        model(x,g).square().mean().backward()
        self.assertGreater(float(model.cov_project.weight.grad.abs().sum()),0)
        self.assertTrue(torch.isfinite(model.cov_project.weight.grad).all())
    def test_forced_zero_after_branch_weights_change_and_wrong_view_count(self):
        model=ViewCovarianceHead(12,5,zero_covariance=True);model.eval()
        x=torch.randn(3,6,12);g=torch.randn(3,5)
        before=model(x,g)
        with torch.no_grad():model.cov_output.bias.add_(10);model.cov_output.weight.add_(2)
        torch.testing.assert_close(before,model(x,g),rtol=0,atol=0)
        with self.assertRaisesRegex(ValueError,'six'):model(x[:,:5],g)
    def test_identical_views_have_zero_covariance(self):
        model=ViewCovarianceHead(12,5)
        cov=model.covariance_features(torch.randn(3,1,12).expand(-1,6,-1))
        torch.testing.assert_close(cov,torch.zeros_like(cov),atol=1e-12,rtol=0)
if __name__=='__main__':unittest.main()
