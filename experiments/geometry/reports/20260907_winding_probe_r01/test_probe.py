import importlib.util
from pathlib import Path

import numpy as np


SCRIPT = Path(__file__).resolve().parents[4] / "scripts" / "winding_number_probe.py"
spec = importlib.util.spec_from_file_location("winding_probe", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def cube():
    vertices = np.array([
        [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
        [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
    ], dtype=float)
    faces = np.array([
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
        [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
    ], dtype=int)
    return vertices, faces


def test_solid_angle_winding_synthetic_contract():
    vertices, faces = cube()
    queries = np.array([[0, 0, 0], [3, 0, 0]], dtype=float)
    closed = module.generalized_winding_number(vertices, faces, queries)
    reversed_faces = module.generalized_winding_number(vertices, faces[:, ::-1], queries)
    opened = module.generalized_winding_number(vertices, faces[:-2], queries[:1])
    assert np.allclose(np.abs(closed), [1.0, 0.0], atol=1e-12)
    assert np.allclose(reversed_faces, -closed, atol=1e-12)
    assert abs(opened[0]) < 0.95
    assert abs(opened[0]) > 0.5


def test_probe_rejects_invalid_faces():
    vertices, faces = cube()
    bad = faces.copy(); bad[0, 0] = len(vertices)
    try:
        module.generalized_winding_number(vertices, bad, np.zeros((1, 3)))
    except ValueError:
        pass
    else:
        raise AssertionError("invalid face index was accepted")


if __name__ == "__main__":
    test_solid_angle_winding_synthetic_contract()
    test_probe_rejects_invalid_faces()
    print("synthetic winding tests PASS")
