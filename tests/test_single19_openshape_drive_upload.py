import tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from scripts.single19_openshape_drive_upload import exact_review,roundtrip
class UploadTests(unittest.TestCase):
 def test_exact_review_required(self):
  fields=['package_manifest_sha256','package_archive_sha256','point_cache_manifest_sha256','point_cache_content_key'];p={k:'x'+k for k in fields};r={'status':'pass',**p};exact_review(p,r)
  for key in fields:
   bad=dict(r);bad[key]='wrong'
   with self.assertRaises(ValueError):exact_review(p,bad)
 def test_readback_full_bytes_must_match(self):
  with tempfile.TemporaryDirectory() as temp:
   root=Path(temp);(root/'outputs').mkdir();p=root/'x';p.write_bytes(b'correct')
   def fake(args,seconds,stdout):stdout.write(b'wrong')
   with patch('scripts.single19_openshape_drive_upload.ROOT',root),patch('scripts.single19_openshape_drive_upload.call',fake):
    with self.assertRaises(RuntimeError):roundtrip('unused',p)
