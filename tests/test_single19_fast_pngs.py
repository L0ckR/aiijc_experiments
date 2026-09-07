import hashlib
import io
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from scripts.single19_fast_pngs import publish_verified, verified_payload


class FastPNGTest(unittest.TestCase):
    def test_range_and_hash_required_before_payload_publication(self):
        data = b'example'
        entry = {'offset': 10, 'size': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
        def response(status=206, value=data):
            return SimpleNamespace(status_code=status, headers={'Content-Range': 'bytes 10-16/99'},
                                   raw=io.BytesIO(value), raise_for_status=lambda: None)
        self.assertEqual(verified_payload(response(), entry), data)
        for value in [response(status=200), response(value=b'corrupt'), response(value=data + b'x')]:
            with self.assertRaises(ValueError):
                verified_payload(value, entry)

    def test_parallel_publication_has_no_temporary_file_collision(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / 'item.png'
            data = b'verified' * 100
            with ThreadPoolExecutor(max_workers=8) as pool:
                list(pool.map(lambda _: publish_verified(destination, data), range(32)))
            self.assertEqual(destination.read_bytes(), data)
            self.assertEqual(list(Path(directory).glob('*.part')), [])
