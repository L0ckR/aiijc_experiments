import io
import tarfile
import tempfile
import unittest
from pathlib import Path
from scripts.download_data import extract_test_prefix


class TestPrefixTests(unittest.TestCase):
    def test_incomplete_test_archive_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            archive=root/'small.tar'
            with tarfile.open(archive,'w') as output:
                info=tarfile.TarInfo('AIC_data/test/object.png')
                info.size=1;output.addfile(info,io.BytesIO(b'x'))
            with self.assertRaisesRegex(RuntimeError,'Unexpected organizer archive layout'):
                extract_test_prefix(archive,root/'output')

    def test_escaping_path_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            archive=root/'unsafe.tar'
            with tarfile.open(archive,'w') as output:
                info=tarfile.TarInfo('AIC_data/test/../../../escaped.png')
                info.size=1;output.addfile(info,io.BytesIO(b'x'))
            with self.assertRaisesRegex(RuntimeError,'Unsafe path'):
                extract_test_prefix(archive,root/'output')
            self.assertFalse((root/'escaped.png').exists())
