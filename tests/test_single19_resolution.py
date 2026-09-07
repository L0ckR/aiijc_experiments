import unittest
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from timm.models.vision_transformer import VisionTransformer,checkpoint_filter_fn
from timm.layers import resample_abs_pos_embed
from safetensors import safe_open
from src.dino_stat_net import DinoStatNet
from scripts.finetune_dinov2 import cache_transform as original_transform
from scripts.single19_resolution_finetune import cache_transform,resolution_config

BACKBONE='vit_so400m_patch16_siglip_384.v2_webli'
class ResolutionTests(unittest.TestCase):
 def setUp(self):torch.set_num_threads(2)
 def test_default_exact_transform_and_config(self):
  config={'backbone':BACKBONE,'size':384,'mean':[.5]*3,'std':[.5]*3}
  image=Image.fromarray(np.random.default_rng(42).integers(0,256,(512,512,3),dtype=np.uint8))
  resolved=resolution_config(config)
  self.assertEqual(config,resolved);self.assertIsNot(config,resolved)
  torch.testing.assert_close(original_transform(config)(image),cache_transform(resolved)(image),rtol=0,atol=0)
  override=resolution_config(config,512);self.assertEqual(config['size'],384)
  self.assertEqual({k:v for k,v in override.items() if k!='size'},{k:v for k,v in config.items() if k!='size'})
 def test_full_frame_raw_normal_semantics(self):
  config={'backbone':BACKBONE,'size':384,'mean':[.5]*3,'std':[.5]*3}
  raw=np.full((512,512,3),255,np.uint8);raw[128:384,128:384]=[128,64,200]
  result=cache_transform(resolution_config(config,512))(Image.fromarray(raw))
  self.assertEqual(tuple(result.shape),(3,512,512));torch.testing.assert_close(result[:,0,0],torch.ones(3))
  expected=torch.from_numpy(raw.copy()).permute(2,0,1).float()/255*2-1
  torch.testing.assert_close(result,expected,rtol=0,atol=2e-7)
 def test_invalid_override(self):
  for size in [0,-1,511,True,512.5]:
   with self.assertRaises(ValueError):resolution_config({'backbone':BACKBONE,'size':384},size)
 def test_real_cached_position_interpolation_and_meta_shape(self):
  revision='5269a45a3c4b03a8efae511eac9bcacdf4bf55e9'
  weights=Path.home()/'.cache/huggingface/hub'/('models--timm--'+BACKBONE)/'snapshots'/revision/'model.safetensors'
  with safe_open(weights,framework='pt',device='cpu') as f:pos=f.get_tensor('pos_embed')
  self.assertEqual(tuple(pos.shape),(1,576,1152))
  with torch.device('meta'):
   model=DinoStatNet(5,image_size=512,pretrained=False,backbone=BACKBONE,unfreeze_pool=True)
   self.assertEqual(tuple(model.backbone.forward_features(torch.empty(6,3,512,512)).shape),(6,1024,1152))
   self.assertEqual(tuple(model(torch.empty(1,6,3,512,512),torch.empty(1,5)).shape),(1,11))
  mapped=checkpoint_filter_fn({'pos_embed':pos},model.backbone)['pos_embed']
  expected=resample_abs_pos_embed(pos,(32,32),num_prefix_tokens=0,interpolation='bicubic',antialias=True)
  self.assertEqual(tuple(mapped.shape),(1,1024,1152));self.assertTrue(torch.isfinite(mapped).all())
  torch.testing.assert_close(mapped,expected,rtol=0,atol=0)
  with torch.device('meta'):baseline=DinoStatNet(5,image_size=384,pretrained=False,backbone=BACKBONE,unfreeze_pool=True)
  torch.testing.assert_close(checkpoint_filter_fn({'pos_embed':pos},baseline.backbone)['pos_embed'],pos,rtol=0,atol=0)
 def test_small_real_forward_after_position_filter(self):
  # Same timm path and grids; narrow CPU model permits an actual512 forward.
  model=VisionTransformer(img_size=512,patch_size=16,embed_dim=16,depth=1,num_heads=2,num_classes=0,class_token=False,global_pool='avg').eval()
  filtered=checkpoint_filter_fn({'pos_embed':torch.randn(1,576,16)},model)
  model.load_state_dict(filtered,strict=False)
  tokens=model.forward_features(torch.randn(1,3,512,512))
  self.assertEqual(tuple(tokens.shape),(1,1024,16));self.assertTrue(torch.isfinite(tokens).all())
