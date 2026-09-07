import unittest
import numpy as np
from scripts.single19_knn_full import describe,vote


class FullKnnTests(unittest.TestCase):
    def test_queries_do_not_change_neighbor_bank_or_other_predictions(self):
        bank=np.eye(3,dtype=np.float32);labels=np.array([[1,0],[0,1],[1,1]],dtype=np.float32)
        original=bank.copy();one=vote(bank,labels,bank[:1],k=2)
        many=vote(bank,labels,np.concatenate([bank[:1],-bank]),k=2)
        np.testing.assert_array_equal(original,bank)
        np.testing.assert_allclose(one,many[:1],atol=0,rtol=0)

    def test_report_uses_supplied_calibration_thresholds(self):
        y=np.tile(np.array([[0]*11,[1]*11],dtype=np.float32),(2,1))
        p=np.where(y,.8,.2);thresholds=np.full(11,.5)
        row=describe(y,p,1.,'product',thresholds)
        self.assertEqual(row['score'],20.)
        thresholds[:]=.9
        self.assertEqual(describe(y,p,1.,'product',thresholds)['score'],0.)

if __name__=='__main__':unittest.main()
