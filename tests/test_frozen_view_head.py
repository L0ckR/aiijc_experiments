import unittest
import torch
from src.frozen_view_head import FrozenViewHead,FrozenLinearHead,metric_label_weights,soft_f1_loss


class FrozenHeadTest(unittest.TestCase):
    def test_smaller_head_reduces_capacity_and_preserves_outputs(self):
        small=FrozenViewHead(16,5,width=128)
        base=FrozenViewHead(16,5,width=256)
        self.assertLess(sum(p.numel() for p in small.parameters()),sum(p.numel() for p in base.parameters()))
        y=small(torch.randn(2,6,16),torch.randn(2,5))
        self.assertEqual(y.shape,(2,11));y.sum().backward()
        self.assertTrue(torch.isfinite(small.project[1].weight.grad).all())

    def test_geometry_without_layernorm_has_finite_gradients(self):
        m=FrozenViewHead(16,5,width=8)
        m.geometry[0]=torch.nn.Identity()
        g=torch.randn(3,5,requires_grad=True)
        output=m(torch.randn(3,6,16),g)
        output.sum().backward()
        self.assertTrue(torch.isfinite(output).all())
        self.assertTrue(torch.isfinite(g.grad).all())
        self.assertGreater(g.grad.abs().sum().item(),0)

    def test_soft_f1_finite_gradients_and_correct_prediction_order(self):
        y=torch.zeros(8,11);y[:4,0]=1;y[4:,-1]=1
        weights=metric_label_weights(y);logits=torch.zeros_like(y,requires_grad=True)
        loss=soft_f1_loss(logits,y,weights);loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(logits.grad.abs().sum().item(),0)
        self.assertLess(soft_f1_loss((y*2-1)*8,y,weights),loss)
    def test_cross_view_context_has_gradients(self):
        m=FrozenViewHead(16,5,width=8,context_blocks=1)
        m(torch.randn(3,6,16),torch.randn(3,5)).sum().backward()
        self.assertGreater(m.context.layers[0].self_attn.in_proj_weight.grad.abs().sum().item(),0)

    def test_positions_start_neutral_and_receive_gradients(self):
        torch.manual_seed(42); base=FrozenViewHead(16,5,width=8).eval()
        torch.manual_seed(42); positioned=FrozenViewHead(16,5,width=8,view_positions=True).eval()
        x=torch.randn(3,6,16);g=torch.randn(3,5)
        torch.testing.assert_close(base(x,g),positioned(x,g))
        positioned(x,g).sum().backward()
        self.assertGreater(positioned.view_position.grad.abs().sum().item(),0)
        with self.assertRaises(ValueError):positioned(x[:,:4],g)

    def test_linear_probe_shape_and_gradients(self):
        m=FrozenLinearHead(16,5);x=torch.randn(3,6,16);g=torch.randn(3,5)
        y=m(x,g);self.assertEqual(y.shape,(3,11));y.sum().backward()
        self.assertGreater(m.classifier[-1].weight.grad.abs().sum().item(),0)

    def test_geometry_and_views_receive_gradients(self):
        model=FrozenViewHead(16,5,width=8)
        x=torch.randn(3,6,16,requires_grad=True);g=torch.randn(3,5,requires_grad=True)
        y=model(x,g);self.assertEqual(y.shape,(3,11));y.sum().backward()
        self.assertGreater(x.grad.abs().sum().item(),0)
        self.assertGreater(g.grad.abs().sum().item(),0)

    def test_loss_group_weights_and_absent_labels(self):
        y=torch.zeros(8,11);y[:4,0]=1;y[:2,1]=1
        w=metric_label_weights(y)
        self.assertAlmostEqual(w.sum().item(),1.)
        self.assertAlmostEqual(w[-1].item(),.5)
        self.assertAlmostEqual((w[0]/w[1]).item(),2.)
        self.assertTrue(torch.isfinite(metric_label_weights(torch.zeros_like(y))).all())

    def test_invariant_to_view_permutation_in_eval(self):
        model=FrozenViewHead(16,5,width=8).eval()
        x=torch.randn(3,6,16);g=torch.randn(3,5)
        torch.testing.assert_close(model(x,g),model(x[:,[5,3,2,0,1,4]],g))
