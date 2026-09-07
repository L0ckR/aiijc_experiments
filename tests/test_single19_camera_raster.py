import unittest,numpy as np
from src.single19_camera_raster import render,axis_bases
class RasterTest(unittest.TestCase):
 def test_zbuffer_and_raw_scale(self):
  v=np.array([[-.4,-.4,0],[.4,-.4,0],[0,.4,0],[-.1,-.1,.2],[.1,-.1,.2],[0,.1,.3]])
  a,m=render(v,np.array([[0,1,2],[3,4,5]]),np.eye(3),32)
  b,n=render(v,np.array([[3,4,5],[0,1,2]]),np.eye(3),32)
  self.assertTrue(np.array_equal(a,b));self.assertTrue(np.array_equal(m,n));self.assertTrue((a[~m]==255).all())
  _,small=render(v*.5,np.array([[0,1,2]]),np.eye(3),32);self.assertLess(small.sum(),m.sum())
 def test_basis_and_degenerate(self):
  self.assertEqual(len(axis_bases()),24)
  for b in axis_bases():self.assertTrue(np.allclose(b@b.T,np.eye(3)))
  _,m=render(np.zeros((3,3)),np.array([[0,1,2]]),np.eye(3),8);self.assertFalse(m.any())
if __name__=='__main__':unittest.main()
