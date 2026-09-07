import unittest
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image
from src.stat_features import distribution,mesh_statistics,render_statistics


class StatisticalFeaturesTest(unittest.TestCase):
    def test_constant_statistics_finite(self):
        self.assertTrue(all(np.isfinite(list(distribution(np.ones(8),'x').values()))))

    def test_translation_scale_invariance_and_determinism(self):
        v=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1.]])
        f=np.array([[0,1,2],[0,1,3],[0,2,3],[1,2,3]])
        a=mesh_statistics(v,f);b=mesh_statistics(v*5+7,f)
        self.assertEqual(a,mesh_statistics(v,f))
        self.assertEqual(a.keys(),b.keys())
        np.testing.assert_allclose(list(a.values()),list(b.values()),atol=1e-7)

    def test_invalid_faces_and_vertices(self):
        v=np.array([[0,0,0],[1,0,0],[0,1,0],[np.nan,0,0]])
        f=np.array([[0,1,2],[0,1,3],[-1,0,1],[0,1,30]])
        a=mesh_statistics(v,f)
        self.assertEqual(a['tri_invalid_faces'],.75)
        self.assertTrue(np.isfinite(list(a.values())).all())

    def test_planar_surface_variation_zero(self):
        a=mesh_statistics(np.array([[0,0,0],[1,0,0],[0,1,0]]),np.array([[0,1,2]]))
        self.assertAlmostEqual(a['local_k24_variation_mean'],0.)

    def test_empty_six_view_render_is_finite(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'white.png'
            Image.new('RGB',(384,256),'white').save(path)
            result=render_statistics(path)
            self.assertTrue(np.isfinite(list(result.values())).all())
            self.assertEqual(result['render_occupancy_max'],0.)

    def test_six_view_occupancy_preserves_view_order(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'views.png'
            image=Image.new('RGB',(384,256),'white')
            image.paste((128,128,255),(0,0,128,128));image.save(path)
            result=render_statistics(path)
            self.assertEqual(result['render_view0_occupancy'],1.)
            self.assertEqual(result['render_view5_occupancy'],0.)
