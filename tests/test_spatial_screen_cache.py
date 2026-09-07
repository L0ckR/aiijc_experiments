import json
import numpy as np
import unittest
import tempfile
from pathlib import Path
from scripts.screen_feature_ideas import load_spatial_cache


def check_spatial_alignment(tmp_path, width=1152):
    values = np.repeat(np.array([[100.], [2.], [4.]], dtype=np.float32), width, axis=1)
    np.savez(tmp_path/'features.npz', ids=['c','a','b'], features=values)
    (tmp_path/'complete.json').write_text(json.dumps({'rows':3,'shape':[3,width]}))
    scaled, scaler = load_spatial_cache(tmp_path, ['a','b','c'], [0,1])
    np.testing.assert_allclose(scaler['mean'], 3.)
    np.testing.assert_allclose(scaler['std'], 1.)
    np.testing.assert_allclose(scaled[:,0], [-1,1,10])
    with unittest.TestCase().assertRaisesRegex(ValueError, 'Missing'):
        load_spatial_cache(tmp_path, ['unknown'], [0])


class SpatialCacheTest(unittest.TestCase):
    def test_dgcnn_alignment_and_training_scaling(self):
        with tempfile.TemporaryDirectory() as directory:
            check_spatial_alignment(Path(directory),2048)

    def test_openshape_alignment_and_training_scaling(self):
        with tempfile.TemporaryDirectory() as directory:
            check_spatial_alignment(Path(directory),1280)

    def test_aesthetic_alignment_and_training_scaling(self):
        with tempfile.TemporaryDirectory() as directory:
            check_spatial_alignment(Path(directory),10)

    def test_alignment_training_scaling_and_missing_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            check_spatial_alignment(Path(directory))

    def test_primitive_alignment_and_training_scaling(self):
        with tempfile.TemporaryDirectory() as directory:
            check_spatial_alignment(Path(directory),60)
