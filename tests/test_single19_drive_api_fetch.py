import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('fetch', Path(__file__).resolve().parents[1] / 'scripts/single19_drive_api_fetch.py')
f = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f)

class Response:
    status_code = 200
    def __enter__(self): return self
    def __exit__(self, *args): pass
    def iter_content(self, **kwargs): yield b'test'

class Http:
    def get(self, *args, **kwargs):
        assert kwargs['timeout'] == (10, 60)
        assert not kwargs['allow_redirects']
        return Response()

class FetchTests(unittest.TestCase):
    def test_actual_pins_allow_only_19_archives(self):
        root = Path(__file__).resolve().parents[1]
        plan = f.pinned_plan(root/'outputs/single19_drive_cache/manifest.json', root/'outputs/single19_drive_remote_files.json')
        self.assertEqual(len(plan), 19)
        self.assertNotIn('restore.py', [a['name'] for a in plan])

    def test_integrity_failure_preserves_old_file(self):
        with tempfile.TemporaryDirectory() as temp:
            d=Path(temp); (d/'a.tar').write_bytes(b'old')
            a={'name':'a.tar','id':'id','bytes':4,'sha256':'0'*64}
            with self.assertRaisesRegex(ValueError,'integrity'): f.fetch_one(Http(),a,d)
            self.assertEqual((d/'a.tar').read_bytes(),b'old')
            self.assertEqual(len(list(d.iterdir())),1)

    def test_verified_write_and_existing_skip(self):
        with tempfile.TemporaryDirectory() as temp:
            d=Path(temp);a={'name':'a.tar','id':'id','bytes':4,'sha256':hashlib.sha256(b'test').hexdigest()}
            self.assertEqual(f.fetch_one(Http(),a,d),'downloaded_verified')
            self.assertEqual(f.fetch_one(None,a,d),'verified_existing')

if __name__ == '__main__': unittest.main()
