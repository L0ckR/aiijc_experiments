"""Streaming original-backend 3D-PAQA with preregistered approximate cross-process replay."""
import argparse,json,sys,time,traceback
from pathlib import Path
import numpy as np,torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.probe_3d_paqa_runtime import load_model,seed_all,infer_one,sha
from src.paqa_features import prepare_paqa_input

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);a=ap.parse_args();cfg=json.loads(Path(a.config).read_text());out=Path(cfg['output']);out.mkdir(exist_ok=True,parents=True)
 if (out/'complete.json').exists():raise FileExistsError('Alreadycomplete')
 assert sha(cfg['manifest'])==cfg['manifest_sha256'];manifest=json.loads(Path(cfg['manifest']).read_text());ids=sum([manifest['parts'][p]['ids'] for p in cfg['parts']],[]);assert len(ids)==3074 and len(set(ids))==3074
 smoke=Path('experiments/geometry/reports/20260907_3d_paqa_runtime_resource_r01');sr=json.loads((smoke/'results.json').read_text());assert sr['status']=='PASS';known=np.load(smoke/'smoke_outputs.npz');assert known['item_id'].tolist()==ids[:16]
 hashes={'runner':sha(__file__),'helper':sha('src/paqa_features.py'),'probe':sha('scripts/probe_3d_paqa_runtime.py'),'config':sha(a.config),'smoke_outputs':sha(smoke/'smoke_outputs.npz')}
 embeddings=np.zeros((3074,512),np.float32);scores=np.zeros((3074,6),np.float32);done=0
 if (out/'partial.npz').exists():
  old=np.load(out/'partial.npz');assert str(old['hashes'])==json.dumps(hashes,sort_keys=True);done=int(old['done']);assert old['item_id'].tolist()==ids;embeddings[:done]=old['embedding'][:done];scores[:done]=old['scores'][:done]
 torch.set_num_threads(2);seed_all(cfg['seed']);model=load_model(cfg);index={p.stem:p for p in Path(cfg['mesh_root']).rglob('*.npz')};assert set(ids)<=set(index);started=time.monotonic();torch.cuda.reset_peak_memory_stats();max_delta=0.;drift=[];max_score_delta=0.;within_max=0.
 for i,item in enumerate(ids):
  if i>=16 and i<done:continue
  d=prepare_paqa_input(index[item],item,n_points=cfg['sample_points'],base_seed=cfg['seed']);seed_all(cfg['seed']);e,s=infer_one(model,{'coord':d.coord,'grid_coord':d.grid_coord,'feat':d.feat})
  if i<16:
   ed=e-known['embedding'][i];sd=s-known['scores'][i];delta=float(abs(ed).max());score_delta=float(abs(sd).max());max_delta=max(max_delta,delta);max_score_delta=max(max_score_delta,score_delta)
   assert delta<=cfg['embedding_atol'] and score_delta<=cfg['score_atol'],(delta,score_delta)
   seed_all(cfg['seed']);e2,s2=infer_one(model,{'coord':d.coord,'grid_coord':d.grid_coord,'feat':d.feat});repeat=max(float(abs(e-e2).max()),float(abs(s-s2).max()));within_max=max(within_max,repeat);assert repeat<=cfg['repeat_atol'],repeat
   erms=float(np.sqrt(np.mean(ed.astype(np.float64)**2)));base_rms=float(np.sqrt(np.mean(known['embedding'][i].astype(np.float64)**2)));srms=float(np.sqrt(np.mean(sd.astype(np.float64)**2)));score_std=float(np.std(known['scores'][i].astype(np.float64)))
   drift.append({'item_id':item,'embedding_max_abs':delta,'score_max_abs':score_delta,'embedding_drift_rms':erms,'embedding_reference_rms':base_rms,'embedding_relative_rms':erms/max(base_rms,1e-12),'score_drift_rms':srms,'score_reference_std':score_std,'score_drift_over_std':srms/max(score_std,1e-12),'withinprocess_max_abs':repeat})
   if i==15:
    (out/'known16_replay.json').write_text(json.dumps({'status':'PASS','reproduction':'approximate numerical replay, not bitexact','embedding_atol':cfg['embedding_atol'],'score_atol':cfg['score_atol'],'repeat_atol':cfg['repeat_atol'],'rows':drift,'hashes':hashes},indent=2)+'\n');print(json.dumps({'known16_gate':'PASS','embedding_max_abs':max_delta,'score_max_abs':max_score_delta,'withinprocess_max_abs':within_max}),flush=True)
  embeddings[i]=e;scores[i]=s;done=max(done,i+1)
  if (i+1)%32==0 or i+1==len(ids):
   np.savez_compressed(out/'partial.tmp.npz',item_id=ids,embedding=embeddings,scores=scores,done=done,hashes=json.dumps(hashes,sort_keys=True));(out/'partial.tmp.npz').replace(out/'partial.npz');print(json.dumps({'rows':done,'seconds':time.monotonic()-started,'peak_bytes':torch.cuda.max_memory_allocated(),'known16_max_abs':max_delta}),flush=True)
 assert done==3074 and np.isfinite(embeddings).all() and np.isfinite(scores).all();np.savez_compressed(out/'features.npz',item_id=ids,embedding=embeddings,scores=scores)
 r={'status':'PASS','rows':3074,'labels_read':False,'shape_embedding':[3074,512],'shape_scores':[3074,6],'seconds':time.monotonic()-started,'peak_bytes':torch.cuda.max_memory_allocated(),'known16_max_abs':max_delta,'known16_score_max_abs':max_score_delta,'withinprocess_max_abs':within_max,'reproduction':'approximate numerical replay; original backend; not bitexact','score_min':scores.min(0).tolist(),'score_max':scores.max(0).tolist(),'score_std':scores.std(0).tolist(),'hashes':hashes,'features_sha256':sha(out/'features.npz')};(out/'complete.json').write_text(json.dumps(r,indent=2)+'\n');(out/'results.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
if __name__=='__main__':
 try:main()
 except Exception as e:
  if '--config' in sys.argv:
   cfg=json.loads(Path(sys.argv[sys.argv.index('--config')+1]).read_text());Path(cfg['output']).mkdir(exist_ok=True,parents=True);(Path(cfg['output'])/'failure.json').write_text(json.dumps({'status':'failed','error':str(e),'type':type(e).__name__},indent=2)+'\n')
  traceback.print_exc();sys.exit(1)
