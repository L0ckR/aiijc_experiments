import unittest
import numpy as np
from scripts.siglip_text_defect_holdout import splice_columns
class SpliceTests(unittest.TestCase):
 def test_selected_only_and_no_mutation(self):
  base=np.zeros((7,11),np.uint8);base[:,-1]=1;candidate=np.ones((7,11),np.uint8);candidate[:,-1]=0;copy=base.copy()
  for columns in [[8],[4],[6],[8,4,6]]:
   result=splice_columns(base,candidate,columns);other=[j for j in range(11) if j not in columns]
   np.testing.assert_array_equal(result[:,columns],candidate[:,columns]);np.testing.assert_array_equal(result[:,other],base[:,other]);np.testing.assert_array_equal(base,copy)
