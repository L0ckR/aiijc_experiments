import importlib.util,tempfile,unittest
from pathlib import Path
import numpy as np
H=Path(__file__).parent;s=importlib.util.spec_from_file_location('a',H/'audit.py');a=importlib.util.module_from_spec(s);s.loader.exec_module(a)
class T(unittest.TestCase):
 def test_gate(self):
  with tempfile.TemporaryDirectory() as d:
   with self.assertRaisesRegex(RuntimeError,'not terminal'):a.gate(Path(d))
 def test_metric_bootstrap(self):
  y=np.zeros((5890,11),np.int8);y[:,0]=1;self.assertEqual(a.manual(y,y)[0]['score'],10);self.assertEqual(a.bootstrap(y,y,y,10,4)['ci95'],[0,0])
if __name__=='__main__':unittest.main()
