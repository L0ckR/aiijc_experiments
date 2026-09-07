#!/usr/bin/env python3
"""Parallel resumable full native 12-view cache; resource runner remains immutable."""
from __future__ import annotations
import argparse,concurrent.futures,hashlib,json,os,shutil,time,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')
import numpy as np
from scripts.render_twelve_view_probe import directions,shade,sha

def one(item,mesh_root,out,size,margin,cams):
 from src.native_normal_raster import prepare_mesh,render_prepared
 with np.load(Path(mesh_root)/(item+'.npz'),allow_pickle=False) as z:v,f=z['vertices'],z['faces']
 prepared=prepare_mesh(v,f,normalization='sphere',margin=margin);ims=[];ms=[]
 for b in cams:
  flat,smooth,mask=render_prepared(prepared,b,size=size)
  if not np.isfinite(flat).all() or not np.isfinite(smooth).all():raise ValueError(f'{item}: nonfinite')
  ims.append(shade(flat,mask));ms.append(mask)
 masks=np.stack(ms)
 if not masks.any():raise ValueError(f'{item}: all views empty')
 arr=np.stack(ims);path=Path(out)/(item+'.npz');tmp=path.with_suffix('.tmp')
 with tmp.open('wb') as h:np.savez_compressed(h,item_id=np.asarray(item),images=arr,masks=masks,camera_matrices=np.asarray(cams),render_size=np.asarray(size),sphere_margin=np.asarray(margin))
 tmp.replace(path);return item,[int(x.sum()) for x in masks]
def main():
 p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);a=p.parse_args();c=json.loads(a.config.read_text());m=json.loads(Path(c['manifest']).read_text());ids=sum((m['parts'][x]['ids'] for x in ('train','calibration','screen')),[]);out=Path(c['output']);out.mkdir(parents=True,exist_ok=True);cams=directions();camhash=hashlib.sha256(np.asarray(cams,dtype='<f8').tobytes()).hexdigest();known=Path(c['resource_cache']);resource=json.loads((known/'complete.json').read_text())
 if resource.get('renderer_sha256')!=c['resource_renderer_sha256']:raise ValueError('resource source mismatch')
 if len(ids)!=3074 or len(set(ids))!=3074:raise ValueError('invalid manifest')
 contract={'config_sha256':sha(a.config),'sources':{s:sha(s) for s in ['scripts/render_twelve_view_cache.py','scripts/render_twelve_view_probe.py','src/native_normal_raster.py','src/native_normal_raster.cpp','src/normal_shading.py']},'ids':ids,'camera_sha256':camhash}
 contract_path=out/'contract.json'
 if contract_path.exists() and json.loads(contract_path.read_text())!=contract:raise ValueError('resume source/config contract differs')
 if (out/'complete.json').exists():raise FileExistsError('Full cache already completed')
 if not contract_path.exists() and any(out.glob('*.npz')):raise ValueError('unversioned existing cache')
 contract_path.write_text(json.dumps(contract,indent=2)+'\n')
 def validate_cached(path,item):
  with np.load(path,allow_pickle=False) as z:
   if (str(z['item_id'].item())!=item or not np.array_equal(z['camera_matrices'],np.asarray(cams)) or z['images'].shape!=(12,c['render_size'],c['render_size'],3) or z['images'].dtype!=np.uint8 or z['masks'].shape!=(12,c['render_size'],c['render_size']) or float(z['sphere_margin'])!=c['sphere_margin']):raise ValueError(f'{item}: cached artifact contract mismatch')
   return [int(x.sum()) for x in z['masks']]
 records={};todo=[]
 for item in ids:
  dst=out/(item+'.npz');src=known/(item+'.npz')
  if dst.exists():records[item]={'status':'reused','foreground_pixels':validate_cached(dst,item)}
  elif src.exists():
   with np.load(src,allow_pickle=False) as z:
    if str(z['item_id'].item())!=item or not np.array_equal(z['camera_matrices'],np.asarray(cams)) or z['images'].shape!=(12,c['render_size'],c['render_size'],3):raise ValueError(f'{item}: resource artifact mismatch')
    pix=[int(x.sum()) for x in z['masks']]
   shutil.copy2(src,dst);records[item]={'status':'copied_resource','foreground_pixels':pix}
  else:todo.append(item)
 started=time.monotonic()
 with concurrent.futures.ProcessPoolExecutor(max_workers=c['workers']) as ex:
  futures=[ex.submit(one,i,c['mesh_root'],str(out),c['render_size'],c['sphere_margin'],cams) for i in todo]
  for future in concurrent.futures.as_completed(futures):
   item,pix=future.result();records[item]={'status':'rendered','foreground_pixels':pix}
   if len(records)%25==0:
    (out/'partial.json').write_text(json.dumps({'records':records,'remaining':len(ids)-len(records)},indent=2))
    print(json.dumps({'rows':len(records),'total':len(ids),'seconds':time.monotonic()-started}),flush=True)
 (out/'complete.json').write_text(json.dumps({'status':'completed','ids':ids,'records':records,'seconds':time.monotonic()-started,'camera_sha256':camhash,'config_sha256':sha(a.config),'renderer_sha256':sha(__file__),'resource_source':str(known/'complete.json')},indent=2)+'\n')
if __name__=='__main__':main()
