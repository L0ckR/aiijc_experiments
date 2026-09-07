#!/usr/bin/env python3
import argparse,json,concurrent.futures,sys,time,hashlib,resource,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import numpy as np,pandas as pd
from src.fast_surface_boundary_features import features,feature_names
def one(item,root):
 with np.load(Path(root)/(item+'.npz'),allow_pickle=False) as z:v,f=z['vertices'],z['faces']
 return item,np.r_[features(v,f),features(v,f,True)]
def main():
 p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);a=p.parse_args();c=json.loads(a.config.read_text());m=json.loads(Path(c['manifest']).read_text());manifest_ids=sum((m['parts'][x]['ids'] for x in ('train','calibration','screen')),[]);ids=list(map(str,c.get('sample_ids',manifest_ids)));out=Path(c['output']);out.mkdir(parents=True,exist_ok=True);values=np.full((len(ids),40),np.nan,np.float32);done=np.zeros(len(ids),bool)
 if not ids or len(ids)!=len(set(ids)) or not set(ids).issubset(manifest_ids):raise ValueError('invalid resource IDs')
 if any((out/n).exists() for n in ('features.npz','complete.json','failure.json')):raise FileExistsError('fresh output required')
 started=time.monotonic()
 with concurrent.futures.ProcessPoolExecutor(c.get('workers',4)) as ex:
  fs={ex.submit(one,i,c['mesh_root']):n for n,i in enumerate(ids)}
  for q in concurrent.futures.as_completed(fs):
   n=fs[q]
   try:item,val=q.result()
   except Exception as exc:
    (out/'failure.json').write_text(json.dumps({'item_id':ids[n],'error':str(exc),'type':type(exc).__name__},indent=2)+'\n');raise
   if item!=ids[n]:raise ValueError('worker ID mismatch')
   values[n]=val;done[n]=True
 if not done.all() or not np.isfinite(values).all():raise RuntimeError('failed ID/nonfinite; no silent partial cache')
 np.savez_compressed(out/'features.npz',item_id=np.asarray(ids),features=values,names=np.asarray(feature_names('raw_')+feature_names('welded_')))
 result={'rows':len(ids),'columns':40,'finite':True,'labels_read':False,'seconds':time.monotonic()-started,'largest_child_maxrss_kib':resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,'config_sha256':hashlib.sha256(a.config.read_bytes()).hexdigest(),'source_sha256':{p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in [__file__,'src/fast_surface_boundary_features.py']}}
 (out/'complete.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
if __name__=='__main__':main()
