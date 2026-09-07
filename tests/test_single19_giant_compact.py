import unittest,tempfile,json
from pathlib import Path
from unittest.mock import patch
import numpy as np,torch
from timm.models.vision_transformer import VisionTransformer
from scripts.single19_giant_compact import validate_split,validate_weights,Net,SPECS,matched_head,validate_restore,RESTORE_MANIFEST_SHA,validate_disk,DISK_REQUIRED_BYTES,WEIGHT_ALLOW_PATTERNS,validate_current_cache,write_artifacts,verify_artifacts,ARTIFACT_NAMES

class GiantGateTests(unittest.TestCase):
 def setUp(self):torch.set_num_threads(2)
 def test_exact_split_and_rejections(self):
  ids=[str(i) for i in range(3074)];f=np.r_[np.full(1553,2),np.ones(1521)]
  parts=validate_split(ids,f,[1553,500,1021]);self.assertEqual([len(p) for p in parts],[1553,500,1021])
  for wrong in [ids[:-1],ids[:-1]+[ids[0]]]:
   with self.assertRaises(ValueError):validate_split(wrong,f,[1553,500,1021])
  f[1]=1
  with self.assertRaises(ValueError):validate_split(ids,f,[1553,500,1021])
 def test_common_head_init_and_rng(self):
  torch.manual_seed(11);before=torch.random.get_rng_state().clone();a=matched_head(2304,5,42);b=matched_head(3072,5,42)
  torch.testing.assert_close(before,torch.random.get_rng_state(),rtol=0,atol=0)
  for n,p in a.state_dict().items():
   if p.shape==b.state_dict()[n].shape:torch.testing.assert_close(p,b.state_dict()[n],rtol=0,atol=0)
 def test_pinned_v2_completion_rejects_legacy_or_tampering(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);(root/'drive_restore_complete.json').write_text('{"complete":true}')
   with self.assertRaises(FileNotFoundError):validate_restore(root)
   marker={'complete':True,'verified':True,'rows':8964,'files':9045,'archives':20,'manifest_sha256':RESTORE_MANIFEST_SHA}
   p=root/'drive_cache_v2_complete.json';p.write_text(json.dumps(marker));self.assertEqual(validate_restore(root),marker)
   for key,value in [('rows',3074),('manifest_sha256','wrong'),('verified',False),('complete',False),('archives',19)]:
    invalid=dict(marker);invalid[key]=value;p.write_text(json.dumps(invalid))
    with self.assertRaises(ValueError):validate_restore(root)
 def test_disk_budget_and_no_duplicate_weight_format(self):
  from types import SimpleNamespace
  with patch('scripts.single19_giant_compact.shutil.disk_usage',return_value=SimpleNamespace(free=DISK_REQUIRED_BYTES-1)):
   with self.assertRaises(RuntimeError):validate_disk('.')
  with patch('scripts.single19_giant_compact.shutil.disk_usage',return_value=SimpleNamespace(free=DISK_REQUIRED_BYTES)):
   self.assertEqual(validate_disk('.'),DISK_REQUIRED_BYTES)
  self.assertEqual(WEIGHT_ALLOW_PATTERNS,['model.safetensors','config.json'])
 def test_current_cache_explicit_identity_and_completion(self):
  with tempfile.TemporaryDirectory() as temp:
   root=Path(temp);(root/'bundle_manifest.json').write_bytes(b'fixture')
   (root/'images_complete.json').write_text(json.dumps({'rows':8964,'all_sha256_verified':True}))
   (root/'complete.json').write_text(json.dumps({'stage':'complete','exitcode':0}))
   with self.assertRaises(ValueError):validate_current_cache(root)
   import hashlib
   with patch('scripts.single19_giant_compact.CURRENT_BUNDLE_SHA',hashlib.sha256(b'fixture').hexdigest()):
    self.assertEqual(validate_current_cache(root)['cache_mode'],'current-fast')
    (root/'complete.json').write_text(json.dumps({'stage':'failed','exitcode':1}))
    with self.assertRaises(ValueError):validate_current_cache(root)
 def test_artifact_manifest_missing_and_tampered_rejected(self):
  with tempfile.TemporaryDirectory() as temp:
   root=Path(temp)/'result';root.mkdir();package=Path(temp)/'package';(package/'scripts').mkdir(parents=True)
   (package/'manifest.json').write_text('{}');(package/'scripts/single19_giant_compact.py').write_text('# fixture');archive=Path(temp)/'package.tar.gz';archive.write_bytes(b'archive')
   for name in ARTIFACT_NAMES:(root/name).write_bytes(name.encode())
   missing=root/ARTIFACT_NAMES[-1];saved=missing.read_bytes();missing.unlink()
   with self.assertRaises(FileNotFoundError):write_artifacts(root,package,archive)
   self.assertFalse((root/'artifacts_manifest.json').exists());missing.write_bytes(saved)
   manifest=write_artifacts(root,package,archive);self.assertEqual(verify_artifacts(root,manifest),manifest)
   self.assertFalse((root/'artifacts_manifest.json.tmp').exists());missing.write_bytes(b'tampered')
   with self.assertRaises(ValueError):verify_artifacts(root,manifest)
 def test_exact_snapshot_path(self):
  with tempfile.TemporaryDirectory() as temp:
   name,rev,_=SPECS['giant'];p=Path(temp)/('models--timm--'+name)/'snapshots'/rev/'model.safetensors';p.parent.mkdir(parents=True);p.write_bytes(b'test')
   self.assertEqual(validate_weights(p,'giant'),p)
   with self.assertRaises(ValueError):validate_weights(p,'so400m')
 def test_trainability_gradient_frozen_and_own_dimensions(self):
  def factory(*a,**kw):return VisionTransformer(img_size=32,patch_size=16,embed_dim=16,depth=6,num_heads=2,num_classes=0,class_token=False,global_pool='map')
  with patch('scripts.single19_giant_compact.validate_weights',return_value=Path('/unused')),patch('timm.create_model',side_effect=factory),patch.dict(SPECS,{'small':('tiny','rev',16)}):
   m=Net('small','unused',5).eval()
  frozen={n:p.detach().clone() for n,p in m.backbone.named_parameters() if not p.requires_grad};before=next(m.backbone.blocks[-4].parameters()).detach().clone()
  opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=1e-4)
  loss=m(torch.randn(1,6,3,32,32),torch.randn(1,5)).square().mean();loss.backward();opt.step()
  self.assertFalse(torch.equal(before,next(m.backbone.blocks[-4].parameters())))
  for n,p in m.backbone.named_parameters():
   if n in frozen:self.assertIsNone(p.grad);torch.testing.assert_close(p,frozen[n],rtol=0,atol=0)
   else:self.assertTrue(n.startswith(('blocks.2.','blocks.3.','blocks.4.','blocks.5.','norm.','attn_pool.')))
  self.assertEqual(m.head.project[1].in_features,32)
