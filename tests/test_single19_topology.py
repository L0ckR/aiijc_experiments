import unittest
import numpy as np
from src.single19_topology import connected_patches,verify_patches

class TopologyTests(unittest.TestCase):
    def test_true_edge_and_disconnected_positions(self):
        v=np.array([[0,0,0],[1,0,0],[0,1,0],[1,1,0],[0,0,0],[1,0,0],[0,1,0]],float)
        f=np.array([[0,1,2],[1,3,2],[4,5,6]])
        r,m=connected_patches(v,f,patches=3,width=4)
        self.assertTrue(verify_patches(f,r));self.assertEqual(m['shared_edge_pairs'],1)
        for ids,mask in zip(r['face_ids'],r['mask']):
            used=set(ids[mask]);self.assertTrue(used<={0,1} or used=={2})
    def test_object_order_isolation_and_determinism(self):
        v=np.array([[0,0,0],[1,0,0],[0,1,0],[1,1,0]],float);f=np.array([[0,1,2],[1,3,2]])
        a,_=connected_patches(v,f);connected_patches(v*2,f[::-1]);b,_=connected_patches(v,f)
        for key in a:np.testing.assert_array_equal(a[key],b[key])
    def test_corrupted_edges_rejected(self):
        v=np.array([[0,0,0],[1,0,0],[0,1,0],[2,0,0],[2,1,0],[3,0,0]],float);f=np.array([[0,1,2],[3,4,5]])
        r,_=connected_patches(v,f,patches=1,width=2)
        r['face_ids'][0]=[0,1];r['mask'][0]=True;r['adjacency'][0,0,1]=r['adjacency'][0,1,0]=True
        with self.assertRaisesRegex(AssertionError,'not_shared_edge'):verify_patches(f,r)
if __name__=='__main__':unittest.main()
