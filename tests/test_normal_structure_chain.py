import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/run_normal_structure_chain.py'


class ChainGates(unittest.TestCase):
    def exercise(self, completed=False):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            out = root / 'out'
            cache = root / 'cache'
            out.mkdir(); cache.mkdir(); (root / 'scripts').mkdir()
            extra = cache / 'features.npz'
            extra.write_bytes(b'example')
            (root / 'head.json').write_text(json.dumps({'report': str(out), 'extra_features': str(extra)}))
            (root / 'cache.json').write_text(json.dumps({'output': str(cache)}))
            if completed:
                (cache / 'results.json').write_text('{}')
                (cache / 'independent_audit.json').write_text(json.dumps({'status': 'PASS', 'features_sha256': '0' * 64}))
                (root / 'scripts/audit_normal_structure_cache.py').write_text('pass\n')
            process = subprocess.run([sys.executable, str(SCRIPT), '--head-config', 'head.json', '--cache-config', 'cache.json', '--extractor-pid', '999999999'], cwd=root, capture_output=True)
            self.assertNotEqual(process.returncode, 0)
            status = json.loads((out / 'chain_status.json').read_text())
            self.assertEqual(status['stage'], 'failed')
            self.assertFalse((out / 'train.log').exists())
            return status

    def test_missing_live_extractor_does_not_restart(self):
        self.assertIn('no automatic restart', self.exercise()['error'])

    def test_completed_cache_with_wrong_audit_hash_never_trains(self):
        self.assertIn('hash does not match', self.exercise(completed=True)['error'])


if __name__ == '__main__':
    unittest.main()
