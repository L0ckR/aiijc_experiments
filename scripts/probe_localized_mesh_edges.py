"""CPU-only resource16 localized mesh-edge maps; no labels or classifier scores."""
import argparse,hashlib,json,resource,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image,ImageDraw
from src.localized_mesh_edge_raster import prepare_localized,render_localized
from scripts.render_twelve_view_probe import directions

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main(c):
 for p,h in c['input_sha256'].items():assert sha(p)==h,p
 out=Path(c['output']);out.mkdir(parents=True,exist_ok=True);assert not (out/'results.json').exists();records=[];start=time.monotonic();normal=[];maps=[];overlay=[]
 for oid in c['sample_ids']:
  tick=time.monotonic()
  with np.load(Path(c['mesh_root'])/(oid+'.npz'),allow_pickle=False) as z:mesh,edge,meta=prepare_localized(z['vertices'],z['faces'])
  images=[];signals=[];overs=[];masks=[]
  for basis in directions()[:6]:
   rgb,mp,mask,ov=render_localized(mesh,edge,basis,size=c['size'],edge_width=c['edge_width']);images.append(rgb);signals.append(mp);overs.append(ov);masks.append(mask)
  images=np.stack(images);signals=np.stack(signals);overs=np.stack(overs);assert np.isfinite(signals).all() and signals.min()>=0 and signals.max()<=1
  with np.load(Path(c['baseline_cache'])/(oid+'.npz'),allow_pickle=False) as z:
   ref=z['images'][:6];assert ref.shape==images.shape;parity=np.array_equal(images,ref);maxabs=int(np.abs(images.astype(int)-ref.astype(int)).max())
  repeat=render_localized(mesh,edge,directions()[0],size=c['size'],edge_width=c['edge_width']);assert np.array_equal(images[0],repeat[0]) and np.array_equal(signals[0],repeat[1])
  rec={'item_id':oid,**meta,'seconds':time.monotonic()-tick,'baseline_exact':bool(parity),'baseline_maxabs':maxabs,'repeat_exact':True,'map_nonzero_pixels_by_channel':(signals>0).sum((0,1,2)).tolist(),'peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024};records.append(rec);normal.append(images);maps.append(signals.astype(np.float16));overlay.append(overs);print(json.dumps(rec),flush=True)
  if len(records)<=4:
   montage=Image.new('RGB',(6*c['size'],3*c['size']),'white')
   for j in range(6):
    for k,arr in enumerate([images[j],np.round(signals[j]*255).astype(np.uint8),overs[j]]):montage.paste(Image.fromarray(arr),(j*c['size'],k*c['size']))
   montage.save(out/(oid+'.png'))
  if time.monotonic()-start>c['deadline_seconds']:raise TimeoutError('resource deadline exceeded')
 dst=out/'resource_maps.npz';np.savez_compressed(dst,item_id=np.asarray(c['sample_ids'],dtype=str),normal=np.stack(normal),edge_maps=np.stack(maps),overlay=np.stack(overlay),camera_matrices=np.asarray(directions()[:6]))
 result={'status':'completed','rows':len(records),'seconds':time.monotonic()-start,'peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'all_baseline_exact':all(r['baseline_exact'] for r in records),'records':records,'features_sha256':sha(dst),'source_sha256':sha(__file__),'input_sha256':c['input_sha256'],'labels_read':False,'interpretation':'Regenerated flat-normal NormalShading grayscale control, same z-buffer camera rig for visible edge maps. Not original organizer PNG alignment. No model score.'};(out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);a=ap.parse_args();main(json.loads(Path(a.config).read_text()))
