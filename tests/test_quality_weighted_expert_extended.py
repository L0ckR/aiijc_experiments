import unittest
import numpy as np
from scripts.evaluate_quality_weighted_expert_extended_r01 import quality_stats
class TestQualityWeightedExtended(unittest.TestCase):
 def test_quality_counts(self):
  m=quality_stats(np.array([1,1,0,0]),np.array([.9,.2,.8,.1]),.5)
  self.assertEqual((m['tp'],m['fp'],m['fn']),(1,1,1))
if __name__=='__main__':unittest.main()
