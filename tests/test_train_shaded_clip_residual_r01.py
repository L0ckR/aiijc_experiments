import unittest,torch
from scripts.train_shaded_clip_residual_r01 import prediction_slice,predict
class Recorder(torch.nn.Module):
 def __init__(self):super().__init__();self.rows=[]
 def forward(self,v,g,s,enabled):self.rows.append(v[:,0,0].clone());return torch.stack([v[:,0,0],g[:,0]],1)
class TestScreenSlice(unittest.TestCase):
 def test_predict_excludes_train1553_and_keeps_all1521_eval_rows(self):
  n=3074;v=torch.arange(n,dtype=torch.float32).reshape(n,1,1).repeat(1,6,3840);g=torch.zeros(n,766);s=torch.zeros(n,6,2048);m=Recorder();p=predict(m,*prediction_slice(v,g,s,1553),False)
  self.assertEqual(p.shape,(1521,2));self.assertEqual([len(x) for x in m.rows],[64]*23+[49]);self.assertTrue(torch.equal(m.rows[0],torch.arange(1553.,1617.)));self.assertTrue(torch.equal(m.rows[-1],torch.arange(3025.,3074.)))
if __name__=='__main__':unittest.main()
