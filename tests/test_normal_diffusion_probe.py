import unittest
import numpy as np
from scripts.normal_diffusion_probe import diffusion_curve
class DiffusionContract(unittest.TestCase):
 def test_constant_has_zero_energy(self):
  x=np.ones((24,24,3));e=diffusion_curve(x,np.ones((24,24),bool));np.testing.assert_array_equal(e,np.zeros(6))
 def test_noise_decays_faster_than_structured_step(self):
  rng=np.random.default_rng(42);noise=rng.normal(size=(32,32,3));step=np.zeros_like(noise);step[:,16:]=1;mask=np.ones((32,32),bool)
  a=diffusion_curve(noise,mask);b=diffusion_curve(step,mask);self.assertLess(a[4]/a[0],b[4]/b[0]);self.assertTrue(np.all(np.diff(a)<=1e-10))
 def test_disconnected_components_do_not_mix(self):
  x=np.zeros((12,12,3));x[:,7:]=5;mask=np.ones((12,12),bool);mask[:,5:7]=False;np.testing.assert_array_equal(diffusion_curve(x,mask),np.zeros(6))
