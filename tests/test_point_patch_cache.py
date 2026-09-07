import json,tempfile,unittest
from pathlib import Path
import numpy as np
from scripts.screen_point_patch_triplet import validate_cache


class PointPatchCacheTest(unittest.TestCase):
    def test_provenance_and_exact_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            np.savez(root/'features.npz',ids=['a','b'],features=np.zeros((2,1152),np.float32))
            (root/'complete.json').write_text(json.dumps({'rows':2,'shape':[2,1152],
                'random_control':False,'labels_used':False}))
            validate_cache(root,['a','b'],False)
            with self.assertRaises(ValueError):validate_cache(root,['b','a'],False)
            with self.assertRaises(ValueError):validate_cache(root,['a','b'],True)
