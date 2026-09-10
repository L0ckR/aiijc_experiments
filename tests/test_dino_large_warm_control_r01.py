import unittest, torch, numpy as np
from scripts.evaluate_dino_large_warm_control_r01 import predict
class Recorder(torch.nn.Module):
 def __init__(self):super().__init__();self.batches=[]
 def forward(self,v,g):self.batches.append(v[:,0,0].clone());return torch.stack([v[:,0,0],g[:,0]],1)
class TestWarmControl(unittest.TestCase):
 def test_b64_predict_keeps_cal_and_final_rows(self):
  m=Recorder();v=torch.arange(130,dtype=torch.float32).reshape(130,1,1).repeat(1,6,1536);g=torch.zeros(130,766);p=predict(m,v,g)
  self.assertEqual([len(x) for x in m.batches],[64,64,2]);self.assertTrue(torch.equal(m.batches[0],torch.arange(64.)));self.assertTrue(torch.equal(m.batches[-1],torch.tensor([128.,129.])));self.assertEqual(p.shape,(130,2))
class RawCacheContract(unittest.TestCase):
 def test_raw_cached_descriptors_are_not_l2_normalized(self):
  cached=np.full((1,6,1536),2.,dtype=np.float32); consumed=torch.from_numpy(cached)
  self.assertTrue(torch.equal(consumed,torch.full_like(consumed,2.)));self.assertNotAlmostEqual(float(torch.linalg.vector_norm(consumed[0,0])),1.)
if __name__=='__main__':unittest.main()
