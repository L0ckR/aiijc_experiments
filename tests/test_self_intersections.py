import unittest
import numpy as np
from src.self_intersections import triangle_intersection_proxy,intersection_features


class SelfIntersectionTest(unittest.TestCase):
    def test_feature_vector_is_finite_and_exposes_crossing_signal(self):
        vertices=np.array([[-1.,-1.,0.],[1.,-1.,0.],[0.,1.,0.],
                           [0.,0.,-1.],[0.,0.,1.],[.8,.4,0.]])
        values=intersection_features(vertices,np.array([[0,1,2],[3,4,5]]))
        self.assertEqual(values.shape,(10,))
        self.assertTrue(np.isfinite(values).all())
        self.assertGreater(values[2],0.)

    def test_crossing_nonadjacent_triangles_are_detected(self):
        vertices=np.array([
            [-1.,-1.,0.],[1.,-1.,0.],[0.,1.,0.],
            [0.,0.,-1.],[0.,0.,1.],[.8,.4,0.],
        ])
        result=triangle_intersection_proxy(vertices,np.array([[0,1,2],[3,4,5]]))
        self.assertEqual(result['intersecting_pairs'],1)
        self.assertEqual(result['intersecting_face_ratio'],1.)

    def test_disjoint_and_vertex_adjacent_triangles_are_not_artifacts(self):
        vertices=np.array([
            [0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[1.,1.,0.],
            [3.,0.,0.],[4.,0.,0.],[3.,1.,0.],
        ])
        result=triangle_intersection_proxy(vertices,np.array([[0,1,2],[1,3,2],[4,5,6]]))
        self.assertEqual(result['intersecting_pairs'],0)
        self.assertEqual(result['intersecting_face_ratio'],0.)
