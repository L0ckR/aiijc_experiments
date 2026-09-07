#!/usr/bin/env python3
"""CPU-native, label-free 6/12 true-camera normal-map cache for a matched DINO probe."""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path.cwd()))
from src.flat_smooth_raster import canonical_bases
from src.normal_shading import NormalShading

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def directions():
    # Ordered canonical six followed by six non-axis diagonal viewing directions.
    base=canonical_bases(); extra=[]
    for toward in ((1,1,1),(-1,1,1),(1,-1,1),(-1,-1,1),(1,1,-1),(-1,-1,-1)):
        z=np.asarray(toward,np.float64); z/=np.linalg.norm(z)
        ref=np.array([0.,0.,1.]) if abs(z[2])<.9 else np.array([0.,1.,0.])
        right=np.cross(ref,z); right/=np.linalg.norm(right); up=np.cross(z,right)
        extra.append(np.stack([right,up,z]))
    return base+extra

def shade(normal,mask):
    # Delegate the already-used NormalShading appearance transform, but retain its
    # mask exactly by encoding white background and RGB normal foreground first.
    rgb=np.full((*mask.shape,3),255,np.uint8); rgb[mask]=np.round((normal[mask]+1)*127.5).clip(0,255).astype(np.uint8)
    return np.asarray(NormalShading()(Image.fromarray(rgb)),np.uint8)
def main():
 p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);a=p.parse_args();c=json.loads(a.config.read_text());out=Path(c['output']);out.mkdir(parents=True,exist_ok=True)
 try: from src.native_normal_raster import prepare_mesh,render_prepared
 except ImportError as e: raise RuntimeError('native normal raster is required before resource execution') from e
 ids=list(map(str,c['sample_ids'])); cams=directions()
 if len(cams)!=12 or not all(np.allclose(x@x.T,np.eye(3),atol=1e-8) for x in cams): raise ValueError('invalid camera matrices')
 records=[];started=time.monotonic()
 for item in ids:
  target=out/(item+'.npz')
  if target.exists(): raise FileExistsError(target)
  with np.load(Path(c['mesh_root'])/(item+'.npz'),allow_pickle=False) as z: v=z['vertices']; f=z['faces']
  prepared=prepare_mesh(v,f,normalization='sphere',margin=float(c['sphere_margin']))
  images=[]; masks=[]
  for basis in cams:
   flat,smooth,mask=render_prepared(prepared,basis,size=int(c['render_size']))
   if not np.isfinite(flat).all() or not np.isfinite(smooth).all(): raise ValueError(f'{item}: nonfinite native raster')
   images.append(shade(flat,mask));masks.append(mask)
  array=np.stack(images); mask_array=np.stack(masks)
  if not mask_array.any(): raise ValueError(f'{item}: all twelve cameras empty despite valid mesh')
  np.savez_compressed(target,item_id=np.asarray(item),images=array,masks=mask_array,camera_matrices=np.asarray(cams),render_size=np.asarray(c['render_size']),sphere_margin=np.asarray(c['sphere_margin']))
  # The six-view arm reads this same file slice, not a separately rerendered source.
  records.append({'item_id':item,'path':str(target),'view_shape':list(array.shape),'foreground_pixels':[int(x.sum()) for x in masks],'empty_views':int(sum(not x.any() for x in masks))})
 (out/'complete.json').write_text(json.dumps({'status':'completed','ids':ids,'records':records,'seconds':time.monotonic()-started,'config_sha256':sha(a.config),'renderer_sha256':sha(__file__),'camera_sha256':hashlib.sha256(np.asarray(cams,dtype='<f8').tobytes()).hexdigest(),'total_foreground_pixels':int(sum(sum(x.sum() for x in np.load(out/(i+'.npz'),allow_pickle=False)['masks']) for i in ids))},indent=2)+'\n')
if __name__=='__main__': main()
