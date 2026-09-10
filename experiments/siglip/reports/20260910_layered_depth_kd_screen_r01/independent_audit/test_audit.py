import importlib.util, unittest
from pathlib import Path
import numpy as np, torch

P=Path(__file__).with_name('audit.py');S=importlib.util.spec_from_file_location('depth_audit',P);A=importlib.util.module_from_spec(S);S.loader.exec_module(A)

class AuditHelpersTest(unittest.TestCase):
 def test_selected_probability_uses_full_parent_batches(self):
  full=np.linspace(-4,4,70*11,dtype=np.float32).reshape(70,11);pos=np.array([1,63,64,69]);selected=full[pos].copy();selected[2,3]+=0.25
  expected=A.probability64(np.array(full,copy=True));patched=np.array(full,copy=True);patched[pos]=selected;expected=A.probability64(patched)[pos]
  self.assertTrue(np.array_equal(A.selected_probability(selected,full,pos),expected))
  with self.assertRaises(AssertionError):A.selected_probability(selected,full,np.array([1,1,64,69]))
 def test_standalone_residual_has_only_two_unbiased_weights(self):
  m=torch.nn.Sequential(torch.nn.Linear(48,64,bias=False),torch.nn.SiLU(),torch.nn.Linear(64,11,bias=False));torch.nn.init.zeros_(m[2].weight)
  state=m.state_dict();self.assertEqual(set(state),{'0.weight','2.weight'});self.assertTrue(np.array_equal(A.residual_logits(state,np.zeros((5,48),np.float32)),np.zeros((5,11),np.float32)))
 def test_manual_score_uses_held_defect_support(self):
  y=np.zeros((3,11),np.int8);y[0,0]=1;y[:2,1]=1;y[:,10]=1;b=y.copy();b[2,1]=1;b[2,10]=0
  score,f,tp,fp,fn=A.manual(y,b);self.assertAlmostEqual(score['artefacts_f1'],(1+2*0.8)/(1+2));self.assertEqual((tp[10],fp[10],fn[10]),(2,0,1));self.assertAlmostEqual(score['score'],10*(score['quality_f1']+score['artefacts_f1']))

if __name__=='__main__':unittest.main()
