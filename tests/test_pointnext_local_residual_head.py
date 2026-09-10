import unittest
import numpy as np
import torch
from src.pointnext_local_residual_head import PointNeXtLocalResidualHead
from pathlib import Path
from scripts.train_pointnext_local_head_r01 import args_for, normalize_points, point_required_paths


class PointNeXtLocalResidualHeadTest(unittest.TestCase):
    def test_zero_residual_is_exact_frozen_view_head_and_gradients_in_train_mode(self):
        torch.manual_seed(7)
        model = PointNeXtLocalResidualHead().train()
        views = torch.randn(2, 6, 3840); geometry = torch.randn(2, 766)
        local = torch.randn(2, 64, 1024); xyz = torch.randn(2, 64, 3)
        native_global = torch.randn(2, 1024); mask = torch.ones(2, 64, dtype=torch.bool)
        torch.manual_seed(99)
        actual = model(views, geometry, local, xyz, native_global, mask, False)
        actual.sum().backward()
        actual_grads = {name: p.grad.detach().clone() for name, p in model.base.named_parameters() if p.grad is not None}
        model.zero_grad(set_to_none=True)
        torch.manual_seed(99)
        expected = model.base(views, geometry)
        expected.sum().backward()
        expected_grads = {name: p.grad.detach().clone() for name, p in model.base.named_parameters() if p.grad is not None}
        self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(actual_grads.keys(), expected_grads.keys())
        for name in actual_grads:
            self.assertTrue(torch.equal(actual_grads[name], expected_grads[name]), name)

    def test_local_and_same_stage_mean_are_distinguishable(self):
        torch.manual_seed(11)
        model = PointNeXtLocalResidualHead().eval()
        views = torch.randn(1, 6, 3840); geometry = torch.randn(1, 766)
        local = torch.randn(1, 64, 1024); xyz = torch.randn(1, 64, 3)
        global_ = torch.randn(1, 1024); mask = torch.ones(1, 64, dtype=torch.bool)
        mean = local.mean(1, keepdim=True).expand_as(local).clone()
        local_logits = model(views, geometry, local, xyz, global_, mask, True)
        mean_logits = model(views, geometry, mean, xyz, global_, mask, True)
        self.assertFalse(torch.equal(local_logits, mean_logits))

    def test_zero_arm_preserves_shared_inputs(self):
        t = {"visual": torch.ones(2,6,3840), "geometry":torch.ones(2,766), "local":torch.ones(2,64,1024), "local_mean":torch.full((2,64,1024),2.), "xyz":torch.ones(2,64,3), "native_global":torch.ones(2,1024), "mask":torch.ones(2,64,dtype=torch.bool)}
        values = args_for(t, "zero", torch.tensor([1]))
        self.assertFalse(values[-1])
        self.assertTrue(torch.equal(values[0],t["visual"][[1]]))
        self.assertTrue(torch.equal(values[3],t["xyz"][[1]]))
        self.assertTrue(torch.equal(values[4],t["native_global"][[1]]))

    def test_train_only_normalization_then_mean(self):
        local = np.zeros((3,64,2),np.float32); local[0]=1; local[1]=3; local[2]=999
        xyz = np.zeros((3,64,3),np.float32); global_ = np.array([[1.,2.],[3.,4.],[999.,999.]],np.float32); mask=np.ones((3,64),bool)
        normalized, mean, _, _, state = normalize_points(local,xyz,global_,mask,2)
        self.assertEqual(state["fit_rows"],2)
        self.assertTrue(np.allclose(mean[2,0],mean[2,-1]))
        # Held out 999 cannot affect the first two fit-row normalization values.
        self.assertTrue(np.allclose(normalized[:2,:,0],np.array([[-1.]*64,[1.]*64])))
        self.assertGreater(float(normalized[2,0,0]), 10.0)  # no post-affine clipping

    def test_point_artifact_path_assembly_never_appends_npy_to_csv_or_json(self):
        paths = point_required_paths(Path('/tmp/pointnext'))
        self.assertIn('/tmp/pointnext/ids.csv', paths)
        self.assertIn('/tmp/pointnext/complete.json', paths)
        self.assertNotIn('/tmp/pointnext/ids.csv.npy', paths)
        self.assertNotIn('/tmp/pointnext/complete.json.npy', paths)

if __name__ == '__main__': unittest.main()
