import importlib.util,unittest
from pathlib import Path
import torch
spec=importlib.util.spec_from_file_location('audit',Path(__file__).resolve().parents[1]/'scripts/single19_gradient_conflict.py');a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
class GradientAuditTests(unittest.TestCase):
 def test_conflict_and_joint_derivative(self):
  q=torch.tensor([1.,0.]);d=torch.tensor([-2.,1.]);s=a.stats(q,d)
  self.assertTrue(s['defect_step_harms_quality']);self.assertTrue(s['joint_step_harms_quality']);self.assertEqual(s['quality_directional_derivative_joint'],1.)
  eps=1e-4;before=0.;after=float(q@(-eps*(q+d)));self.assertAlmostEqual((after-before)/eps,s['quality_directional_derivative_joint'],places=5)
 def test_positive_and_zero_gradients(self):
  self.assertFalse(a.stats(torch.tensor([1.,2.]),torch.tensor([2.,1.]))['defect_step_harms_quality'])
  s=a.stats(torch.zeros(2),torch.ones(2));self.assertEqual(s['cosine'],0);self.assertFalse(s['joint_step_harms_quality'])
if __name__=='__main__':unittest.main()
