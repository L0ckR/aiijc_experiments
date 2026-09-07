import hashlib,shutil,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from scripts.single19_drive_bootstrap_v2 import metadata,copy_verified
class BootstrapTests(unittest.TestCase):
    def test_interrupted_copy_removes_temporary(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);source=root/'source';dest=root/'destination';source.write_bytes(b'asset');dest.write_bytes(b'previous valid')
            with patch('scripts.single19_drive_bootstrap_v2.shutil.copyfileobj',side_effect=TimeoutError('deadline')):
                with self.assertRaises(TimeoutError):copy_verified(source,dest,'0'*64,5)
            self.assertEqual(dest.read_bytes(),b'previous valid');self.assertEqual(list(root.glob('.download-*')),[])
    def test_missing_or_incomplete_ready_fails_closed(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            with self.assertRaises(FileNotFoundError):metadata(p,p)
            (p/'READY.json').write_text('{"complete": false}')
            with self.assertRaises(ValueError):metadata(p,p)
    def test_addon_corruption_rejected_before_base_access(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);source=Path('outputs/single19_drive_cache_addon_v2')
            for name in ('READY.json','addon.tar.gz','manifest.json','manifest.sha256'):shutil.copyfile(source/name,p/name)
            with (p/'addon.tar.gz').open('ab') as f:f.write(b'corrupt')
            with self.assertRaises(ValueError):metadata(p/'absentbase',p)
    def test_atomic_copy_resume_and_checksum_failure(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);src=p/'src';dest=p/'dest';src.write_bytes(b'good');digest=hashlib.sha256(b'good').hexdigest()
            self.assertEqual(copy_verified(src,dest,digest,4),'copied')
            self.assertEqual(copy_verified(src,dest,digest,4),'reused')
            src.write_bytes(b'bad')
            with self.assertRaises(ValueError):copy_verified(src,dest,'0'*64,3)
            self.assertEqual(dest.read_bytes(),b'good')
if __name__=='__main__':unittest.main()
