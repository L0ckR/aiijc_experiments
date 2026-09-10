import unittest
import numpy as np
import torch
from scripts.evaluate_profile_supcon_frozen5890_r01 import predict, verify_known_prefix

class Recorder(torch.nn.Module):
    def __init__(self): super().__init__(); self.seen=[]
    def forward(self, views, geometry):
        self.seen.append(views[:,0,0].detach().clone())
        return torch.stack([views[:,0,0], geometry[:,0]], 1)

class FrozenEvaluatorTests(unittest.TestCase):
 def test_actual_predict_keeps_known64_then_final_two_rows(self):
  m=Recorder(); v=torch.arange(66,dtype=torch.float32).reshape(66,1,1).repeat(1,6,3840); g=torch.zeros(66,766)
  p=predict(m,v,g)
  self.assertEqual([len(x) for x in m.seen],[64,2])
  self.assertTrue(torch.equal(m.seen[0],torch.arange(64,dtype=torch.float32)))
  self.assertTrue(torch.equal(m.seen[1],torch.tensor([64.,65.])))
  self.assertEqual(p.shape,(66,2)); self.assertTrue(np.allclose(p[:64,0],1/(1+np.exp(-np.arange(64)))))
 def test_known_prefix_replay_accepts_exact_and_rejects_changed_value(self):
  p=np.arange(64*11,dtype=np.float32).reshape(64,11); verify_known_prefix(p,p.copy())
  changed=p.copy();changed[-1,-1]+=1
  with self.assertRaisesRegex(AssertionError,'known64 raw replay fails'): verify_known_prefix(changed,p)
if __name__=='__main__':unittest.main()
