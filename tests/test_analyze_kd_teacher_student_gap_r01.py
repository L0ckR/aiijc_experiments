import unittest
import numpy as np
from scripts.analyze_kd_teacher_student_gap_r01 import complementarity,quality_cohorts,validate_binary_labels_before_cast
class GapTests(unittest.TestCase):
 def test_fractional_label_is_rejected_before_cast(self):
  x=np.zeros((1,11),float);x[0,0]=.5
  with self.assertRaises(ValueError): validate_binary_labels_before_cast(x)
 def test_complementarity_counts_and_quality_partition(self):
  y=np.array([[1]*11,[0]*11],np.int8);t=y.copy();s=y.copy();s[0,0]=0;s[1,10]=1
  rows=complementarity(y,t,s);self.assertEqual(rows[0]['teacher_correct_student_wrong'],1);self.assertEqual(rows[10]['teacher_correct_student_wrong'],1)
  q=quality_cohorts(y[:,10],t[:,10],s[:,10]);self.assertEqual(sum(q.values()),2);self.assertEqual(q['bad_student_only_fp'],1)
if __name__=='__main__':unittest.main()
