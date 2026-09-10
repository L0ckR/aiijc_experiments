import json,tempfile,unittest
from pathlib import Path
import torch
from scripts.train_component_zero_visual_control_r01 import args,load_orders
class TestZeroVisualControl(unittest.TestCase):
 def test_argument_extra_visual_is_zero_and_other_inputs_survive(self):
  x={'organizer':torch.ones(2,6,3),'zero':torch.zeros(2,9,4),'geometry':torch.ones(2,5),'relation':torch.ones(2,9,15),'slot_valid':torch.ones(2,9,dtype=torch.bool),'visual_valid':torch.ones(2,9,dtype=torch.bool)}
  a=args(x,torch.tensor([0,1]));self.assertEqual(torch.count_nonzero(a[1]).item(),0);self.assertTrue(torch.equal(a[0],x['organizer']));self.assertTrue(torch.equal(a[2],x['geometry']))
 def test_orders_require_all_rows_each_epoch(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'x.json';p.write_text(json.dumps([[0,1,2]]*40));self.assertEqual(len(load_orders(p,3)),40)
   p.write_text(json.dumps([[0,1,1]]*40));
   with self.assertRaises(ValueError):load_orders(p,3)
if __name__=='__main__':unittest.main()
