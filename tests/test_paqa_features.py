"""Dependency-free deterministic checks for 3D-PAQA CPU preprocessing."""
from __future__ import annotations

import tempfile
from pathlib import Path
import unittest

import numpy as np

from src.paqa_features import PAQAInputError, prepare_paqa_input, stable_item_seed


def _write_tetra(path: Path) -> None:
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
    faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int32)
    np.savez(path, vertices=vertices, faces=faces)


class PAQAFeatureTests(unittest.TestCase):
    def test_deterministic_qt_contract_and_white_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            mesh = Path(directory) / "mesh.npz"
            _write_tetra(mesh)
            first = prepare_paqa_input(mesh, "object-a", n_points=2000)
            second = prepare_paqa_input(mesh, "object-a", n_points=2000)
        self.assertEqual(first.seed, stable_item_seed("object-a"))
        self.assertTrue(np.array_equal(first.coord, second.coord))
        self.assertTrue(np.array_equal(first.grid_coord, second.grid_coord))
        self.assertTrue(np.array_equal(first.feat, second.feat))
        self.assertEqual(first.feat.shape[1], 11)
        self.assertEqual(first.coord.dtype, np.float32)
        self.assertEqual(first.grid_coord.dtype, np.int64)
        self.assertTrue(np.all(first.grid_coord >= 0))
        self.assertTrue(np.array_equal(first.coord, first.feat[:, :3]))
        self.assertTrue(np.all(first.feat[:, 3:6] == 1.0))
        self.assertTrue(np.all(first.feat[:, 9:] == 1.0))

    def test_rejects_invalid_face_indices(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.npz"
            np.savez(path, vertices=np.zeros((3, 3), dtype=np.float32), faces=np.array([[0, 1, 3]], dtype=np.int32))
            with self.assertRaisesRegex(PAQAInputError, "out of bounds"):
                prepare_paqa_input(path, "bad", n_points=10)


if __name__ == "__main__":
    unittest.main()
