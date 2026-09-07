import unittest
import numpy as np
from src.topology import welded_topology


class TopologyTests(unittest.TestCase):
    def test_triangle_soup_closed_tetrahedron(self):
        vertices=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],dtype=float)
        faces=np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3]])
        soup=vertices[faces].reshape(-1,3)
        result=welded_topology(soup,np.arange(12).reshape(-1,3))
        self.assertEqual(result['weld_boundary_edge_ratio'],0)
        self.assertEqual(result['weld_largest_component_ratio'],1)
        self.assertAlmostEqual(result['weld_euler_over_faces'],.5)

    def test_open_surface_and_explicit_limit(self):
        vertices=np.array([[0,0,0],[1,0,0],[0,1,0]],dtype=float)
        faces=np.array([[0,1,2]])
        self.assertEqual(welded_topology(vertices,faces)['weld_boundary_edge_ratio'],1)
        self.assertEqual(welded_topology(vertices,faces,max_faces=0),{'weld_topology_available':0.0})
