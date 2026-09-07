import unittest
import pandas as pd
from scripts.compare_reproduction import align


class ReproductionTests(unittest.TestCase):
    def test_aligns_by_id_not_row_position(self):
        reference=pd.DataFrame({'item_id':['a','b'],'quality':[0,1]})
        actual=reference.iloc[::-1].copy()
        left,right=align(reference,actual,['quality'])
        self.assertTrue(left.equals(right))

    def test_duplicate_ids_are_rejected(self):
        reference=pd.DataFrame({'item_id':['a','b'],'quality':[0,1]})
        actual=pd.DataFrame({'item_id':['a','a'],'quality':[0,1]})
        with self.assertRaisesRegex(ValueError,'duplicate IDs'):
            align(reference,actual,['quality'])
