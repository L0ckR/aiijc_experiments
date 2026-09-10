import unittest

import numpy as np

from src.native_layered_depth import EPSILON, render_prepared
from src.native_normal_raster import PreparedMesh


def layered_planes(depths: list[float], reverse: bool = False) -> PreparedMesh:
    vertices, faces = [], []
    for index, depth in enumerate(depths):
        start = len(vertices)
        vertices.extend(((-0.8, -0.8, depth), (0.8, -0.8, depth), (0.0, 0.8, depth)))
        face = [start, start + 1, start + 2]
        faces.append(face[::-1] if reverse else face)
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    triangles = vertices[faces]
    area_normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    return PreparedMesh(vertices, faces, area_normals, np.zeros_like(vertices))


def mesh_from_faces(vertices, faces) -> PreparedMesh:
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    triangles = vertices[faces]
    area_normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    return PreparedMesh(vertices, faces, area_normals, np.zeros_like(vertices))


def square(half_extent: float, depth: float) -> tuple[np.ndarray, np.ndarray]:
    vertices = np.asarray(
        [
            (-half_extent, -half_extent, depth),
            (half_extent, -half_extent, depth),
            (half_extent, half_extent, depth),
            (-half_extent, half_extent, depth),
        ],
        dtype=np.float64,
    )
    return vertices, np.asarray(((0, 1, 2), (0, 2, 3)), dtype=np.int64)


class NativeLayeredDepthTests(unittest.TestCase):
    basis = np.eye(3, dtype=np.float64)

    def render(self, mesh: PreparedMesh, epsilon: float = EPSILON):
        return render_prepared(mesh, self.basis, size=16, epsilon=epsilon)

    def test_single_plane_has_only_first_layer(self):
        depth1, depth2, mask1, mask2 = self.render(layered_planes([0.25]))
        self.assertTrue(mask1.any())
        self.assertFalse(mask2.any())
        np.testing.assert_allclose(depth1[mask1], 0.25, atol=1e-14, rtol=0)
        self.assertTrue(np.equal(depth2, 0).all())
        self.assertTrue(np.equal(depth1[~mask1], 0).all())

    def test_duplicate_coplanar_faces_do_not_create_second_layer(self):
        depth1, _, mask1, mask2 = self.render(layered_planes([0.2, 0.2]))
        self.assertTrue(mask1.any())
        self.assertFalse(mask2.any())
        np.testing.assert_allclose(depth1[mask1], 0.2, atol=1e-14, rtol=0)

    def test_two_and_three_planes_select_nearest_two_distinct_depths(self):
        for planes in ((0.1, 0.4), (-0.3, 0.1, 0.4)):
            depth1, depth2, mask1, mask2 = self.render(layered_planes(planes))
            self.assertTrue(np.array_equal(mask1, mask2))
            np.testing.assert_allclose(depth1[mask1], 0.4, atol=1e-14, rtol=0)
            np.testing.assert_allclose(depth2[mask2], 0.1, atol=1e-14, rtol=0)
            np.testing.assert_allclose(depth1[mask1] - depth2[mask2], 0.3, atol=1e-14, rtol=0)

    def test_face_permutation_and_winding_leave_layers_unchanged(self):
        baseline = self.render(layered_planes((0.4, 0.1, -0.3)))
        mesh = layered_planes((0.4, 0.1, -0.3), reverse=True)
        permutation = np.asarray((2, 0, 1), dtype=np.int64)
        permuted = PreparedMesh(
            mesh.vertices,
            mesh.faces[permutation],
            mesh.area_normals[permutation],
            mesh.vertex_normals,
        )
        actual = self.render(permuted)
        for expected_array, actual_array in zip(baseline[2:], actual[2:]):
            np.testing.assert_array_equal(actual_array, expected_array)
        for expected_array, actual_array in zip(baseline[:2], actual[:2]):
            np.testing.assert_allclose(actual_array, expected_array, atol=1e-14, rtol=0)

    def test_sub_epsilon_and_intermediate_chain_cannot_replace_fixed_front_layer(self):
        front = 0.4
        depths = (front - 2 * EPSILON, front - EPSILON / 2, front)
        baseline = self.render(layered_planes(depths))
        shuffled = self.render(layered_planes(tuple(reversed(depths)), reverse=True))
        for expected_array, actual_array in zip(baseline[2:], shuffled[2:]):
            np.testing.assert_array_equal(actual_array, expected_array)
        for expected_array, actual_array in zip(baseline[:2], shuffled[:2]):
            np.testing.assert_allclose(actual_array, expected_array, atol=1e-14, rtol=0)
        depth1, depth2, mask1, mask2 = baseline
        np.testing.assert_allclose(depth1[mask1], front, atol=1e-14, rtol=0)
        np.testing.assert_allclose(depth2[mask2], front - 2 * EPSILON, atol=1e-14, rtol=0)

    def test_zero_area_normal_is_skipped_like_native_normal_raster(self):
        mesh = layered_planes((0.3,))
        skipped = PreparedMesh(mesh.vertices, mesh.faces, np.zeros_like(mesh.area_normals), mesh.vertex_normals)
        _, _, mask1, mask2 = self.render(skipped)
        self.assertFalse(mask1.any())
        self.assertFalse(mask2.any())

    def test_closed_box_returns_front_and_back_without_shared_edge_layer(self):
        vertices = np.asarray(
            [
                (-0.4, -0.4, -0.4), (0.4, -0.4, -0.4),
                (0.4, 0.4, -0.4), (-0.4, 0.4, -0.4),
                (-0.4, -0.4, 0.4), (0.4, -0.4, 0.4),
                (0.4, 0.4, 0.4), (-0.4, 0.4, 0.4),
            ],
            dtype=np.float64,
        )
        faces = np.asarray(
            [
                (4, 5, 6), (4, 6, 7),  # front, shared diagonal
                (0, 2, 1), (0, 3, 2),  # back, shared diagonal
                (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5),
                (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7),
            ],
            dtype=np.int64,
        )
        depth1, depth2, mask1, mask2 = self.render(mesh_from_faces(vertices, faces))
        interior = np.s_[6:10, 6:10]
        self.assertTrue(mask1[interior].all())
        self.assertTrue(mask2[interior].all())
        np.testing.assert_allclose(depth1[interior], 0.4, atol=1e-14, rtol=0)
        np.testing.assert_allclose(depth2[interior], -0.4, atol=1e-14, rtol=0)
        np.testing.assert_allclose(depth1[interior] - depth2[interior], 0.8, atol=1e-14, rtol=0)

    def test_small_hidden_patch_is_the_only_second_layer(self):
        large_vertices, large_faces = square(0.8, 0.4)
        patch_vertices, patch_faces = square(0.2, 0.1)
        patch_faces = patch_faces + len(large_vertices)
        combined = mesh_from_faces(
            np.concatenate((large_vertices, patch_vertices)),
            np.concatenate((large_faces, patch_faces)),
        )
        large_depth, _, large_mask, _ = self.render(mesh_from_faces(large_vertices, large_faces))
        patch_depth, _, patch_mask, _ = self.render(mesh_from_faces(patch_vertices, patch_faces - len(large_vertices)))
        depth1, depth2, mask1, mask2 = self.render(combined)
        np.testing.assert_array_equal(mask1, large_mask)
        np.testing.assert_array_equal(mask2, patch_mask)
        self.assertFalse(np.any(mask2 & ~mask1))
        self.assertLess(mask2.sum(), mask1.sum())
        np.testing.assert_allclose(depth1[mask1], large_depth[large_mask], atol=1e-14, rtol=0)
        np.testing.assert_allclose(depth2[mask2], patch_depth[patch_mask], atol=1e-14, rtol=0)
        np.testing.assert_allclose(depth1[mask2] - depth2[mask2], 0.3, atol=1e-14, rtol=0)

    def test_invalid_inputs_fail_closed(self):
        mesh = layered_planes((0.2,))
        with self.assertRaises(ValueError):
            render_prepared(mesh, np.ones((3, 3)), size=16)
        with self.assertRaises(ValueError):
            self.render(mesh, epsilon=0.0)
        invalid = PreparedMesh(mesh.vertices, np.array([[0, 1, 99]], dtype=np.int64), mesh.area_normals, mesh.vertex_normals)
        with self.assertRaises(ValueError):
            self.render(invalid)


if __name__ == "__main__":
    unittest.main()
