"""Label-blind missing train/test PAQA extraction and exact pinned-cache assembly."""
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
 assert c['cpu_prep_workers']==2 and c['prefetch']==4 and c['grid_size']==.02 and c['batch_size']==1
 for p,h in c['source_hashes'].items():assert sha(p)==h,p
 train_ids=np.load(c['train_id_source'])['item_id'].astype(str).tolist();test_ids=pd.read_csv(c['test_ids'],usecols=['item_id'],dtype={'item_id':str}).item_id.tolist();assert len(train_ids)==8964 and len(test_ids)==669 and len(set(train_ids+test_ids))==9633
 cached={}
 for path in c['reuse_caches']:
  old=np.load(path);assert old['embedding'].shape==(len(old['item_id']),512) and old['scores'].shape==(len(old['item_id']),6)
  for j,item in enumerate(old['item_id'].astype(str)):
   assert item not in cached and item in set(train_ids);cached[item]=(old['embedding'][j],old['scores'][j])
 assert len(cached)==6077
 ids=[item for item in train_ids+test_ids if item not in cached];assert len(ids)==3556 and sum(x in set(train_ids) for x in ids)==2887
 ref=np.load(c['reference']);known=ref['item_id'][:16].tolist();assert not set(ids)&set(ref['item_id'].tolist());jobs=known+ids
 paths=[p for root in c['mesh_roots'] for p in Path(root).rglob('*.npz')];index={p.stem:p for p in paths};assert len(index)==len(paths) and set(jobs)<=set(index)
 hashes={'runner':sha(__file__),'config':sha(a.config),**c['source_hashes']};embedding=np.zeros((3556,512),np.float32);scores=np.zeros((3556,6),np.float32);done=0
 if (out/'partial.npz').exists():
  old=np.load(out/'partial.npz');assert str(old['hashes'])==json.dumps(hashes,sort_keys=True) and old['item_id'].tolist()==ids;done=int(old['done']);embedding[:done]=old['embedding'][:done];scores[:done]=old['scores'][:done]
 jobs=known+ids[done:];started=time.monotonic();torch.set_num_threads(1);drift=[]
 # Start all CPU workers before the first CUDA initialization. Workers never touch CUDA.
 with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('fork')) as pool:
  pending={i:pool.submit(prepare,(index[item],item,c['sample_points'],c['seed'])) for i,item in enumerate(jobs[:4])};seed_all(c['seed']);model=load_model(c);torch.cuda.reset_peak_memory_stats()
  for i,item in enumerate(jobs):
   data=pending.pop(i).result()
   if i+4<len(jobs):
    nxt=jobs[i+4];pending[i+4]=pool.submit(prepare,(index[nxt],nxt,c['sample_points'],c['seed']))
   seed_all(c['seed']);e,s=infer_one(model,data)
   if i<16:
    de=float(abs(e-ref['embedding'][i]).max());ds=float(abs(s-ref['scores'][i]).max());seed_all(c['seed']);ee,ss=infer_one(model,data);repeat=max(float(abs(e-ee).max()),float(abs(s-ss).max()));assert de<=c['embedding_atol'] and ds<=c['score_atol'] and repeat<=c['repeat_atol'],(item,de,ds,repeat)
    drift.append({'item_id':item,'embedding_max_abs':de,'score_max_abs':ds,'withinprocess_max_abs':repeat})
    if i==15:(out/'known16_replay.json').write_text(json.dumps({'status':'PASS','rows':drift,'reproduction':'approximate, not bitexact'},indent=2)+'\n');print('KNOWN16 PASS',flush=True)
    continue
   embedding[done]=e;scores[done]=s;done+=1
   if done%32==0 or done==3556:
    np.savez_compressed(out/'partial.tmp.npz',item_id=ids,embedding=embedding,scores=scores,done=done,hashes=json.dumps(hashes,sort_keys=True));(out/'partial.tmp.npz').replace(out/'partial.npz');print(json.dumps({'rows':done,'seconds':time.monotonic()-started,'peak_bytes':torch.cuda.max_memory_allocated()}),flush=True)
 assert done==3556 and np.isfinite(embedding).all() and np.isfinite(scores).all();assert all(sha(p)==h for p,h in c['source_hashes'].items())
 np.savez_compressed(out/'missing_features.npz',item_id=ids,embedding=embedding,scores=scores)
 for j,item in enumerate(ids):cached[item]=(embedding[j],scores[j])
 artifacts={}
 for split,order in [('train',train_ids),('test',test_ids)]:
  ee=np.asarray([cached[item][0] for item in order],np.float32);ss=np.asarray([cached[item][1] for item in order],np.float32);assert np.isfinite(ee).all() and np.isfinite(ss).all();path=out/(split+'_features.npz');np.savez_compressed(path,item_id=order,embedding=ee,scores=ss);artifacts[str(path)]=sha(path)
 r={'status':'PASS','rows':9633,'new_rows':3556,'train_rows':8964,'test_rows':669,'artifacts':artifacts,'labels_read':False,'seconds':time.monotonic()-started,'peak_bytes':torch.cuda.max_memory_allocated(),'hashes':hashes,'missing_features_sha256':sha(out/'missing_features.npz'),'reproduction':'approximate original backend, two CPU prep workers, single GPU'};(out/'complete.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
if __name__=='__main__':
 try:main()
 except Exception as e:
  if '--config' in sys.argv:
   c=json.loads(Path(sys.argv[sys.argv.index('--config')+1]).read_text());out=Path(c['output']);out.mkdir(parents=True,exist_ok=True);(out/'failure.json').write_text(json.dumps({'status':'failed','error':str(e),'type':type(e).__name__},indent=2)+'\n')
  traceback.print_exc();sys.exit(1)
