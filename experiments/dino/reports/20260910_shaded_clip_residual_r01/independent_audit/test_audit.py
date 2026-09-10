import importlib.util,tempfile,unittest
from pathlib import Path
import numpy as np
HERE=Path(__file__).parent;sp=importlib.util.spec_from_file_location('a',HERE/'audit.py');a=importlib.util.module_from_spec(sp);sp.loader.exec_module(a)
class Tests(unittest.TestCase):
 def test_gate(self):
  with tempfile.TemporaryDirectory() as d:
   with self.assertRaisesRegex(RuntimeError,'not terminal'):a.gate(Path(d))
 def test_manual_and_zero_bootstrap(self):
  y=np.zeros((8,11),np.int8);y[:,0]=1;s,*_=a.manual(y,y);self.assertEqual(s['score'],10);self.assertEqual(a.bootstrap(y,y,y,20,4)['ci95'],[0,0])
 def test_orders(self):
  x=a.orders(42,17);self.assertEqual(len(x),40);self.assertTrue(all(sorted(v.tolist())==list(range(17)) for v in x));self.assertFalse(np.array_equal(x[0],x[1]))
if __name__=='__main__':unittest.main()
