import unittest
import numpy as np
from scripts.train_nested_stack7_kd_profile_control_r01 import profile_permutation

class ProfilePermutationTests(unittest.TestCase):
    def test_preserves_complete_eleven_bit_profiles_and_deranges_non_singletons(self):
        # Rows 0 and 1 share the first eight bits but differ in bit 10: they must never mix.
        y=np.zeros((5,11),dtype=np.int64);y[0,0]=y[1,0]=1;y[1,10]=1;y[2,2]=y[3,2]=1;y[4,9]=1
        ids=[f'id{i}' for i in range(len(y))];donor,record=profile_permutation(ids,y,20260910)
        self.assertTrue(np.array_equal(y,y[donor]))
        self.assertNotEqual(donor[2],2);self.assertNotEqual(donor[3],3)
        self.assertEqual(donor[4],4);self.assertEqual(record['non_singleton_fixed_points'],0)
        self.assertNotIn(donor[0], [1]);self.assertNotIn(donor[1], [0])
    def test_rejects_nonbinary_before_cast(self):
        with self.assertRaises(ValueError): profile_permutation(['a'],np.array([[2]*11]),1)
if __name__=='__main__':unittest.main()
