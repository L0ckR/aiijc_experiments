import json,tempfile,unittest
from pathlib import Path
from scripts.compare_screen_pair import aligned_parts


class TestScreenPair(unittest.TestCase):
    def test_rejects_changed_split(self):
        with tempfile.TemporaryDirectory() as directory:
            a=Path(directory)/'a';b=Path(directory)/'b';a.mkdir();b.mkdir()
            parts={p:{'ids':[p]} for p in ['train','calibration','screen']}
            for root in [a,b]:(root/'manifest.json').write_text(json.dumps({'parts':parts}))
            self.assertEqual(aligned_parts(a,b),parts)
            parts['screen']['ids']=['different']
            (b/'manifest.json').write_text(json.dumps({'parts':parts}))
            with self.assertRaisesRegex(ValueError,'Mismatched'):aligned_parts(a,b)
