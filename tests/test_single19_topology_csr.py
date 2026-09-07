import unittest
import numpy as np
from src.single19_topology import connected_patches,verify_patches

class CsrTests(unittest.TestCase):
    def compare(self,v,f):
        a,ma=connected_patches(v,f,patches=8,width=8)
        b,mb=connected_patches(v,f,patches=8,width=8,csr=True)
        for key in a:np.testing.assert_array_equal(a[key],b[key])
        self.assertEqual(ma,mb);self.assertTrue(verify_patches(f,b))
    def test_nonmanifold_duplicate_degenerate_disconnected(self):
        v=np.random.default_rng(1).normal(size=(10,3))
        self.compare(v,np.array([[0,1,2],[1,0,3],[0,1,4],[0,1,2],[5,5,6],[7,8,9]]))
    def test_large_degenerate_fan_is_not_adjacency(self):
        v=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
        f=np.zeros((3000,3),np.int64)
        self.compare(v,f)
    def test_real_large_fan_stays_bounded(self):
        v=np.random.default_rng(1).normal(size=(3002,3))
        f=np.column_stack([np.zeros(3000,int),np.ones(3000,int),np.arange(2,3002)])
        with self.assertRaisesRegex(ValueError,'nonmanifold_budget'):
            connected_patches(v,f,csr=True)
    def test_grid(self):
        v=np.array([[x,y,0] for x in range(5) for y in range(5)],float)
        f=[]
        for x in range(4):
            for y in range(4):
                a=x*5+y;f.extend([[a,a+1,a+5],[a+1,a+6,a+5]])
        self.compare(v,np.array(f))
if __name__=='__main__':unittest.main()
