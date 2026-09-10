import unittest,numpy as np,tempfile,pathlib
from scripts.evaluate_shaded_clip_frozen5890_r01 import validate_prediction,validate_binary,ids
class Gates(unittest.TestCase):
 def test_malformed_shapes_rejected(self):
  with self.assertRaises(ValueError):validate_prediction(np.zeros((2,10),np.float32),2)
  with self.assertRaises(ValueError):validate_binary(np.zeros((2,11),np.float32),2)
 def test_duplicate_ids_rejected(self):
  p=pathlib.Path(tempfile.mkstemp(suffix='.csv')[1]);p.write_text('item_id\na\na\n')
  with self.assertRaises(ValueError):ids(p)
if __name__=='__main__':unittest.main()
