import unittest,torch
from src.single19_uni3d_checkpoint import validated_state
class CheckpointTests(unittest.TestCase):
 def test_exact_shape_and_optional_all_prefix(self):
  shape={'a':[2,3],'b':[]};state={'a':torch.empty(2,3),'b':torch.tensor(1.)}
  self.assertEqual(set(validated_state({'module':state},shape)),set(shape))
  self.assertEqual(set(validated_state({'module':{'module.'+k:v for k,v in state.items()}},shape)),set(shape))
 def test_missing_unexpected_shape_mixed_and_non_tensor_fail(self):
  expected={'a':[2],'b':[1]}
  cases=[{'module':{'a':torch.empty(2)}},{'module':{'a':torch.empty(2),'b':torch.empty(2)}},{'module':{'a':torch.empty(2),'module.b':torch.empty(1)}},{'module':{'a':'not tensor','b':torch.empty(1)}},{'state_dict':{}}]
  for case in cases:
   with self.assertRaises(ValueError):validated_state(case,expected)
