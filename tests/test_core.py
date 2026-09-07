from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.data import split_six_views, MultiViewDataset
from src.features import extract_mesh_features, extract_render_features
from src.metrics import competition_score, optimize_thresholds


class CoreTests(unittest.TestCase):
    def test_geometry_buffer_is_writable_for_torch(self):
        frame=pd.DataFrame({'item_id':['a']})
        features=pd.DataFrame({'item_id':['a'],'x':[1.]})
        dataset=MultiViewDataset(frame,{},features)
        self.assertTrue(dataset.geometry.flags.writeable)
        dataset.geometry[0,0]=2.
        self.assertEqual(features.x.iloc[0],1.)

    def test_split_six_views(self):
        image = Image.new("RGB", (1536, 1024), "white")
        views = split_six_views(image)
        self.assertEqual(len(views), 6)
        self.assertEqual({v.size for v in views}, {(512, 512)})

    def test_metric_and_thresholds(self):
        y = np.array([[1, 0], [0, 1], [1, 0]], dtype=np.int8)
        p = np.array([[.9, .1], [.2, .8], [.7, .3]], dtype=np.float32)
        thresholds = optimize_thresholds(y, p)
        self.assertEqual(competition_score(y, p >= thresholds)["score"], 20.0)

    def test_feature_extractors(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            vertices = np.array([[0,0,0], [1,0,0], [0,1,0], [0,0,1]], dtype=np.float32)
            faces = np.array([[0,2,1], [0,1,3], [0,3,2], [1,2,3]], dtype=np.int32)
            np.savez_compressed(directory / "tetra.npz", vertices=vertices, faces=faces)
            image = Image.new("RGB", (1536, 1024), "white"); image.save(directory / "views.png")
            mesh = extract_mesh_features(str(directory / "tetra.npz")); render = extract_render_features(str(directory / "views.png"))
            self.assertEqual(mesh["boundary_edge_ratio"], 0.0)
            self.assertEqual(mesh["log_components"], np.log1p(1))
            self.assertEqual(render["nearly_empty_views"], 6.0)


if __name__ == "__main__": unittest.main()
