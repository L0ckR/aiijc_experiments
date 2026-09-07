import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from scripts.production_new_signals_blend_v2 import path_hashes


class ProvenanceSerializationTests(unittest.TestCase):
    def test_path_and_string_inputs_produce_json_serializable_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config with spaces.json'
            path.write_bytes(b'{"seed":42}\n')
            expected = hashlib.sha256(path.read_bytes()).hexdigest()
            for source in (path, str(path)):
                restored = json.loads(json.dumps(path_hashes([source])))
                self.assertEqual(restored, {str(path): expected})


if __name__ == '__main__':
    unittest.main()
