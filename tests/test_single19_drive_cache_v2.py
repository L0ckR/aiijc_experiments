import io,json,tarfile,tempfile,unittest
from pathlib import Path
from scripts.single19_drive_cache_v2 import canonical,sha,restore,relative

class CacheTests(unittest.TestCase):
    def make(self,root):
        base=root/'base';addon=root/'addon';base.mkdir();addon.mkdir();(base/'manifest.json').write_text('{}')
        payload=b'verified training asset';archive=base/'one.tar'
        with tarfile.open(archive,'w') as t:
            info=tarfile.TarInfo('images/a.png');info.size=len(payload);t.addfile(info,io.BytesIO(payload))
        import hashlib
        manifest={'version':2,'rows':1,'base_manifest_sha256':sha(base/'manifest.json'),'archives':[{'location':'base','name':'one.tar','bytes':archive.stat().st_size,'sha256':sha(archive)}],'files':{'images/a.png':{'bytes':len(payload),'sha256':hashlib.sha256(payload).hexdigest()}}}
        (addon/'manifest.json').write_bytes(canonical(manifest));(addon/'manifest.sha256').write_text(sha(addon/'manifest.json'))
        return base,addon,payload
    def test_resume_skips_valid_and_repairs_corrupt(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);b,a,p=self.make(root);out=root/'out'
            self.assertEqual(restore(b,a,out)['written'],1)
            self.assertEqual(restore(b,a,out)['skipped'],1)
            (out/'images/a.png').write_bytes(b'broken')
            self.assertEqual(restore(b,a,out)['written'],1)
            self.assertEqual((out/'images/a.png').read_bytes(),p)
    def test_active_job_and_symlink_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);b,a,_=self.make(root);out=root/'out';out.mkdir();(out/'job.pid').write_text('123')
            with self.assertRaises(ValueError):restore(b,a,out)
            (out/'job.pid').unlink();(out/'images').symlink_to(b,target_is_directory=True)
            with self.assertRaises(ValueError):restore(b,a,out)
    def test_unsafe_paths(self):
        for name in ('../escape','/root/a','x\\a'):
            with self.assertRaises(ValueError):relative(name)
if __name__=='__main__':unittest.main()
