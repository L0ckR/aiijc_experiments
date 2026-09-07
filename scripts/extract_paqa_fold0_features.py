"""Label-blind fold0 PAQA extraction: bounded four-process CPU prep, single GPU."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,json,sys,time,traceback,multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np,pandas as pd,torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.probe_3d_paqa_runtime import load_model,seed_all,infer_one,sha
from src.paqa_features import prepare_paqa_input

def prepare(task):
 path,item,n,seed=task;d=prepare_paqa_input(path,item,n_points=n,base_seed=seed)
 return {'coord':d.coord,'grid_coord':d.grid_coord,'feat':d.feat}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);a=ap.parse_args();c=json.loads(Path(a.config).read_text());out=Path(c['output']);out.mkdir(parents=True,exist_ok=True);assert not (out/'complete.json').exists()
 assert c['cpu_prep_workers']==4 and c['prefetch']==8 and c['grid_size']==.02 and c['batch_size']==1
 for p,h in c['source_hashes'].items():assert sha(p)==h,p
 folds=pd.read_csv(c['folds'],dtype={'item_id':str});ids=folds.loc[folds['fold']==0,'item_id'].tolist();assert len(ids)==3003 and len(set(ids))==3003
 ref=np.load(c['reference']);known=ref['item_id'][:16].tolist();assert not set(ids)&set(ref['item_id'].tolist());jobs=known+ids
 index={p.stem:p for p in Path(c['mesh_root']).rglob('*.npz')};assert set(jobs)<=set(index)
 hashes={'runner':sha(__file__),'config':sha(a.config),**c['source_hashes']};embedding=np.zeros((3003,512),np.float32);scores=np.zeros((3003,6),np.float32);done=0
 if (out/'partial.npz').exists():
  old=np.load(out/'partial.npz');assert str(old['hashes'])==json.dumps(hashes,sort_keys=True) and old['item_id'].tolist()==ids;done=int(old['done']);embedding[:done]=old['embedding'][:done];scores[:done]=old['scores'][:done]
 jobs=known+ids[done:];started=time.monotonic();torch.set_num_threads(1);drift=[]
 # Start all CPU workers before the first CUDA initialization. Workers never touch CUDA.
 with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('fork')) as pool:
  pending={i:pool.submit(prepare,(index[item],item,c['sample_points'],c['seed'])) for i,item in enumerate(jobs[:8])};seed_all(c['seed']);model=load_model(c);torch.cuda.reset_peak_memory_stats()
  for i,item in enumerate(jobs):
   data=pending.pop(i).result()
   if i+8<len(jobs):
    nxt=jobs[i+8];pending[i+8]=pool.submit(prepare,(index[nxt],nxt,c['sample_points'],c['seed']))
   seed_all(c['seed']);e,s=infer_one(model,data)
   if i<16:
    de=float(abs(e-ref['embedding'][i]).max());ds=float(abs(s-ref['scores'][i]).max());seed_all(c['seed']);ee,ss=infer_one(model,data);repeat=max(float(abs(e-ee).max()),float(abs(s-ss).max()));assert de<=c['embedding_atol'] and ds<=c['score_atol'] and repeat<=c['repeat_atol'],(item,de,ds,repeat)
    drift.append({'item_id':item,'embedding_max_abs':de,'score_max_abs':ds,'withinprocess_max_abs':repeat})
    if i==15:(out/'known16_replay.json').write_text(json.dumps({'status':'PASS','rows':drift,'reproduction':'approximate, not bitexact'},indent=2)+'\n');print('KNOWN16 PASS',flush=True)
    continue
   embedding[done]=e;scores[done]=s;done+=1
   if done%32==0 or done==3003:
    np.savez_compressed(out/'partial.tmp.npz',item_id=ids,embedding=embedding,scores=scores,done=done,hashes=json.dumps(hashes,sort_keys=True));(out/'partial.tmp.npz').replace(out/'partial.npz');print(json.dumps({'rows':done,'seconds':time.monotonic()-started,'peak_bytes':torch.cuda.max_memory_allocated()}),flush=True)
 assert done==3003 and np.isfinite(embedding).all() and np.isfinite(scores).all();assert all(sha(p)==h for p,h in c['source_hashes'].items())
 np.savez_compressed(out/'features.npz',item_id=ids,embedding=embedding,scores=scores);r={'status':'PASS','rows':3003,'labels_read':False,'seconds':time.monotonic()-started,'peak_bytes':torch.cuda.max_memory_allocated(),'hashes':hashes,'features_sha256':sha(out/'features.npz'),'reproduction':'approximate original backend, four CPU prep workers, single GPU'};(out/'complete.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
if __name__=='__main__':
 try:main()
 except Exception as e:
  if '--config' in sys.argv:
   c=json.loads(Path(sys.argv[sys.argv.index('--config')+1]).read_text());out=Path(c['output']);out.mkdir(parents=True,exist_ok=True);(out/'failure.json').write_text(json.dumps({'status':'failed','error':str(e),'type':type(e).__name__},indent=2)+'\n')
  traceback.print_exc();sys.exit(1)
