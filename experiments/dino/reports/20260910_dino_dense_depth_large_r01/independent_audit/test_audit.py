import importlib.util,json,tempfile,unittest
from pathlib import Path
import numpy as np
P=Path(__file__).with_name('audit.py');S=importlib.util.spec_from_file_location('large_audit',P);M=importlib.util.module_from_spec(S);S.loader.exec_module(M)
class TestAudit(unittest.TestCase):
 def test_terminal_gate_rejects_before_all_complete(self):
  with tempfile.TemporaryDirectory() as td:
   p=Path(td)
   for name,value in [('raw_complete.json',{'status':'completed','held_labels_read':False,'records':[{}]*4}),('calibration_complete.json',{'status':'running','held_labels_read':False}),('results.json',{'status':'completed'})]:(p/name).write_text(json.dumps(value))
   with self.assertRaises(RuntimeError):M.terminal_gate(p)
 def test_terminal_gate_rejects_label_staging_claim(self):
  with tempfile.TemporaryDirectory() as td:
   p=Path(td)
   for name,value in [('raw_complete.json',{'status':'completed','held_labels_read':True,'records':[{}]*4}),('calibration_complete.json',{'status':'completed','held_labels_read':False}),('results.json',{'status':'completed'})]:(p/name).write_text(json.dumps(value))
   with self.assertRaises(RuntimeError):M.terminal_gate(p)
 def test_manual_metric(self):
  y=np.zeros((3,11),dtype=np.uint8);b=np.zeros_like(y);y[:,0]=[1,1,0];b[:,0]=[1,0,1];y[:,-1]=[1,0,1];b[:,-1]=[1,0,0]
  score,f,tp,fp,fn=M.manual(y,b)
  self.assertEqual((tp[0],fp[0],fn[0]),(1,1,1));self.assertEqual(f[0],.5);self.assertEqual(f[-1],2/3);self.assertAlmostEqual(score['artefacts_f1'],.5);self.assertAlmostEqual(score['score'],10*(.5+2/3))
if __name__=='__main__':unittest.main()
