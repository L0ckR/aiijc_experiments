import unittest
import pandas as pd
from scripts.benchmark_component_scalar_incremental_r01 import COMPONENT_COLUMNS, AVAILABILITY_COLUMN, component_block
class TestComponentBlock(unittest.TestCase):
 def test_train_only_imputation_and_constant_drop(self):
  ids=['a','b','c']; train=['a','b']; frame=pd.DataFrame({c:[1.,None,99.] for c in COMPONENT_COLUMNS},index=ids)
  block,prep=component_block(frame,ids,train)
  self.assertEqual(prep['dropped_constant_train1553'],COMPONENT_COLUMNS)
  self.assertEqual(block.shape,(3,1))
  self.assertEqual(block.columns.tolist(),[AVAILABILITY_COLUMN])
 def test_unavailable_is_explicit_and_train_median_only(self):
  ids=['a','b','c']; train=['a','b']; frame=pd.DataFrame({c:[1.,2.,999.] for c in COMPONENT_COLUMNS},index=ids);frame.loc['b',COMPONENT_COLUMNS]=float('nan')
  block,prep=component_block(frame,ids,train)
  self.assertIn(AVAILABILITY_COLUMN,prep['kept_columns']);self.assertEqual(block.loc['b',AVAILABILITY_COLUMN],0.)
  self.assertEqual(prep['medians_train1553'][COMPONENT_COLUMNS[0]],1.)
if __name__=='__main__':unittest.main()
