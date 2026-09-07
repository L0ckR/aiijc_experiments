"""Synthetic archive integrity and extraction containment checks."""
import hashlib
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path
from single19_drive_restore import restore


def make_archive(path, files):
    with tarfile.open(path, 'w:gz') as archive:
        for name, data in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))


def fixture(root, unsafe=False):
    cache = root / 'cache'
    cache.mkdir()
    png = b'tiny-fixture-image'
    ranges = json.dumps([{'id': 'fixture', 'sha256': hashlib.sha256(png).hexdigest()}]).encode()
    code = {'png_ranges.json': ranges, 'src/example.py': b'print(1)\n'}
    code['bundle_manifest.json'] = json.dumps({'sha256': {k: hashlib.sha256(v).hexdigest() for k, v in code.items()}}).encode()
    if unsafe:
        code['../escape.txt'] = b'bad'
    make_archive(cache / 'code.tar.gz', code)
    make_archive(cache / 'pngs.tar.gz', {'images/fixture.png': png})
    manifest = {'archives': [{'name': name, 'bytes': (cache / name).stat().st_size,
                             'sha256': hashlib.sha256((cache / name).read_bytes()).hexdigest(), 'kind': kind}
                            for name, kind in [('code.tar.gz', 'code_bundle'), ('pngs.tar.gz', 'train_pngs')]]}
    (cache / 'manifest.json').write_text(json.dumps(manifest))
    return cache


class RestoreTests(unittest.TestCase):
    def test_round_trip_and_complete_marker(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = restore(fixture(root), root / 'output')
            self.assertEqual(result['rows'], 1)
            self.assertTrue((root / 'output/images_complete.json').exists())

    def test_corruption_rejected_before_output_created(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = fixture(root)
            (cache / 'pngs.tar.gz').write_bytes(b'corrupt')
            with self.assertRaises(ValueError):
                restore(cache, root / 'output')
            self.assertFalse((root / 'output').exists())

    def test_traversal_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(ValueError):
                restore(fixture(root, unsafe=True), root / 'output')
            self.assertFalse((root / 'escape.txt').exists())


if __name__ == '__main__':
    unittest.main()
