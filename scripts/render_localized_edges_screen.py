"""Bounded CPU streaming/resume renderer; no labels, fit or GPU inference."""
import argparse,concurrent.futures,hashlib,json,os,resource,sys,time,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.localized_mesh_edge_raster import prepare_localized,render_localized,library
from scripts.render_twelve_view_probe import directions

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for x in iter(lambda:f.read(8*1024*1024),b''):h.update(x)
 return h.hexdigest()
def atomic_json(p,obj):
 p=Path(p);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2)+'\n');tmp.replace(p)
def check_arrays(z,item,size,cameras):
 assert str(z['item_id'].item())==item
 for k in ('normal','overlay'):assert z[k].shape==(6,size,size,3) and z[k].dtype==np.uint8
 assert z['edge_maps'].shape==(6,size,size,3) and z['edge_maps'].dtype==np.float16
 assert np.isfinite(z['edge_maps']).all() and z['edge_maps'].min()>=0 and z['edge_maps'].max()<=1
 assert np.array_equal(z['camera_matrices'],cameras)
_RESOURCE=None

def one(item,c,contract_hash):
 global _RESOURCE
 start=time.monotonic();out=Path(c['output']);dst=out/(item+'.npz');meta=out/(item+'.json');meshpath=Path(c['mesh_root'])/(item+'.npz');basepath=Path(c['baseline_cache'])/(item+'.npz');meshsha=sha(meshpath);basesha=sha(basepath);cams=np.asarray(directions()[:6]);size=c['size']
 if dst.exists() or meta.exists():
  if not(dst.exists() and meta.exists()):raise ValueError(f'{item}: partial published artifact; inspect before recovery')
  rec=json.loads(meta.read_text());assert rec['contract_sha256']==contract_hash and rec['mesh_sha256']==meshsha and rec['baseline_sha256']==basesha and rec['artifact_sha256']==sha(dst)
  with np.load(dst,allow_pickle=False) as z:check_arrays(z,item,size,cams)
  return {**rec,'resumed':True}
 with np.load(basepath,allow_pickle=False) as z:
  assert str(z['item_id'].item())==item and np.array_equal(z['camera_matrices'][:6],cams)
  baseline=z['images'][:6].copy();assert baseline.shape==(6,size,size,3) and baseline.dtype==np.uint8
 reused=False;stats={}
 if item in c['resource_ids']:
  assert meshsha==c['resource_mesh_sha256'][str(meshpath)]
  if _RESOURCE is None:
   with np.load(c['resource_maps'],allow_pickle=False) as z:_RESOURCE={k:z[k].copy() for k in z.files}
  ids=_RESOURCE['item_id'].tolist();assert ids.count(item)==1;k=ids.index(item);normal=_RESOURCE['normal'][k];overlay=_RESOURCE['overlay'][k];maps=_RESOURCE['edge_maps'][k];assert np.array_equal(_RESOURCE['camera_matrices'],cams);reused=True;stats={'resource_reuse':True}
 else:
  with np.load(meshpath,allow_pickle=False) as z:mesh,edge,stats=prepare_localized(z['vertices'],z['faces'])
  images=[];signals=[];overs=[]
  for basis in cams:
   rgb,mp,mask,ov=render_localized(mesh,edge,basis,size=size,edge_width=c['edge_width']);images.append(rgb);signals.append(mp.astype(np.float16));overs.append(ov)
  normal=np.stack(images);overlay=np.stack(overs);maps=np.stack(signals)
 arrays={'item_id':np.asarray(item,dtype=str),'normal':normal,'overlay':overlay,'edge_maps':maps,'camera_matrices':cams};check_arrays(arrays,item,size,cams)
 delta=np.abs(normal.astype(np.int16)-baseline.astype(np.int16));changed=int(np.any(normal!=baseline,axis=-1).sum());tmp=dst.with_suffix(f'.{os.getpid()}.tmp')
 with tmp.open('wb') as f:np.savez_compressed(f,**arrays)
 with np.load(tmp,allow_pickle=False) as z:check_arrays(z,item,size,cams)
 digest=sha(tmp);tmp.replace(dst)
 rec={'item_id':item,'contract_sha256':contract_hash,'mesh_sha256':meshsha,'baseline_sha256':basesha,'artifact_sha256':digest,'artifact_bytes':dst.stat().st_size,'baseline_exact':changed==0,'baseline_maxabs':int(delta.max()),'baseline_changed_pixels':changed,'seconds':time.monotonic()-start,'peak_worker_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'map_nonzero_pixels_by_channel':(maps>0).sum((0,1,2)).tolist(),'reused_resource':reused,'geometry':stats};atomic_json(meta,rec);return rec

def main(path):
 c=json.loads(Path(path).read_text());assert c['workers']==4 and c['size']==336 and c['edge_width']==1.25
 for p,h in c['input_sha256'].items():assert sha(p)==h,p
 manifest=json.loads(Path(c['manifest']).read_text());ids=sum((manifest['parts'][p]['ids'] for p in ('train','calibration','screen')),[]);assert [len(manifest['parts'][p]['ids']) for p in ('train','calibration','screen')]==[1553,500,1021] and len(set(ids))==3074
 out=Path(c['output']);out.mkdir(parents=True,exist_ok=True);report=Path(c['report']);contract={'config_sha256':sha(path),'input_sha256':c['input_sha256'],'item_ids':ids,'camera_matrices':np.asarray(directions()[:6]).tolist(),'mesh_policy':'SHA256 each raw NPZ before reading arrays; saved per item and rechecked on resume','baseline_policy':'SHA256 each native baseline NPZ; compare all6images per item; mismatch reported not replaced'};encoded=json.dumps(contract,sort_keys=True).encode();ch=hashlib.sha256(encoded).hexdigest();cp=out/'contract.json'
 if cp.exists():assert json.loads(cp.read_text())==contract,'Resume contract differs'
 elif any(out.iterdir()):raise ValueError('Nonempty output without provenance contract')
 else:atomic_json(cp,contract)
 if (out/'complete.json').exists():raise FileExistsError('Completed cache cannot be rerun')
 library();start=time.monotonic();records={};status={'status':'running','pid':os.getpid(),'started_unix':time.time(),'rows':0,'total':len(ids),'config_sha256':sha(path),'contract_sha256':ch,'output':str(out)};atomic_json(report/'progress.json',status)
 try:
  with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
   todo=iter(ids);pending={}
   for _ in range(8):
    item=next(todo,None)
    if item is not None:pending[pool.submit(one,item,c,ch)]=item
   while pending:
    done,_=concurrent.futures.wait(pending,timeout=20,return_when=concurrent.futures.FIRST_COMPLETED)
    for future in done:
     item=pending.pop(future);rec=future.result();records[item]=rec
     new=next(todo,None)
     if new is not None:pending[pool.submit(one,new,c,ch)]=new
    status.update(rows=len(records),seconds=time.monotonic()-start,nonexact_baseline_rows=sum(not r['baseline_exact'] for r in records.values()),resource_reused=sum(r['reused_resource'] for r in records.values()),last_update_unix=time.time());atomic_json(report/'progress.json',status);print(json.dumps(status),flush=True)
  result={**status,'status':'completed','rows':len(records),'all_baseline_exact':all(r['baseline_exact'] for r in records.values()),'max_baseline_abs':max(r['baseline_maxabs'] for r in records.values()),'artifact_bytes':sum(r['artifact_bytes'] for r in records.values()),'peak_worker_rss_mib':max(r['peak_worker_rss_mib'] for r in records.values()),'labels_read':False,'records':records};assert len(records)==3074
  atomic_json(out/'complete.json',result);atomic_json(report/'results.json',result);atomic_json(report/'progress.json',{k:v for k,v in result.items() if k!='records'})
 except BaseException as e:
  status.update(status='failed',error=repr(e),traceback=traceback.format_exc(),seconds=time.monotonic()-start);atomic_json(report/'failure.json',status);atomic_json(report/'progress.json',status);raise
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);main(p.parse_args().config)
