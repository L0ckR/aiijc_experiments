import argparse,hashlib,json
from pathlib import Path
import sys
import numpy as np,pandas as pd,torch
from sklearn.metrics import average_precision_score,f1_score
ROOT=Path(__file__).resolve().parents[5];sys.path.insert(0,str(ROOT))
from src.frozen_view_head import FrozenViewHead
from src.tabular_pipeline import assemble,cleaned_geometry
from src.calibration_thresholds import optimize_f1_thresholds
from src.metrics import competition_score
from src.config import TARGET_COLUMNS
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ids_sha(x):return hashlib.sha256('\n'.join(x).encode()).hexdigest()
def predict(m,v,g):
 m.eval();o=[]
 with torch.inference_mode():
  for i in range(0,len(v),64):o.append(torch.sigmoid(m(torch.from_numpy(v[i:i+64]),torch.from_numpy(g[i:i+64]))).numpy().reshape(-1))
 return np.concatenate(o).astype('f8')
def transform(frame,ids,s):
 x=frame.loc[ids,s['columns']].replace([np.inf,-np.inf],np.nan).astype(float);x=x.fillna(pd.Series(np.asarray(s['median']),index=s['columns']));return np.clip((x.to_numpy('f4')-np.asarray(s['mean'],'f4'))/np.asarray(s['std'],'f4'),-10,10).astype('f4')
def qstats(y,p,b):return {'ap':float(average_precision_score(y,p)),'f1':float(f1_score(y,b,zero_division=0)),'tp':int(((y==1)&(b==1)).sum()),'fp':int(((y==0)&(b==1)).sum()),'fn':int(((y==1)&(b==0)).sum()),'tn':int(((y==0)&(b==0)).sum())}
def boot(y,base,cand,n,seed):
 rng=np.random.default_rng(seed);d=[]
 for _ in range(n):
  i=rng.integers(0,len(y),len(y));d.append(10*(f1_score(y[i],cand[i],zero_division=0)-f1_score(y[i],base[i],zero_division=0)))
 return {'replicates':n,'seed':seed,'mean':float(np.mean(d)),'ci95':np.quantile(d,[.025,.975]).tolist(),'conditional_on_fixed_predictions':True}
def main(path):
 spec=json.loads(path.read_text());cp=ROOT/spec['run_config'];c=json.loads(cp.read_text());assert sha(cp)==spec['run_config_sha256'] and sha(ROOT/'scripts/train_quality_outer_split_expert_r01.py')==spec['runner_sha256']
 for p,h in c['input_sha256'].items():assert sha(ROOT/p)==h,p
 out=ROOT/c['output'];primary=json.loads((out/'results.json').read_text());assert primary['status']=='completed' and primary['fits']==6
 splits=json.loads((ROOT/c['splits']).read_text())['outer_splits'];labels=pd.read_csv(ROOT/c['labels'],dtype={'item_id':str}).set_index('item_id');all_ids=labels.index.tolist();loc={x:i for i,x in enumerate(all_ids)}
 with np.load(ROOT/c['evaluation_predictions'],allow_pickle=False) as z:assert np.array_equal(z['item_id'].astype(str),np.asarray(all_ids));assert np.array_equal(z['labels'],labels.loc[all_ids,TARGET_COLUMNS].to_numpy('i1'));base=z['stack7_binary'].astype('i1')
 assert competition_score(labels.loc[all_ids,TARGET_COLUMNS].to_numpy('i1'),base)['score']==c['baseline_score']
 did=pd.read_csv(ROOT/c['dino_ids'],dtype={'item_id':str}).item_id.tolist();sid=pd.read_csv(ROOT/c['siglip_ids'],dtype={'item_id':str}).item_id.tolist();di=pd.Index(did).get_indexer(all_ids);si=pd.Index(sid).get_indexer(all_ids)
 d=np.asarray(np.load(ROOT/c['dino_cache'],mmap_mode='r')[di],'f4');s=np.asarray(np.load(ROOT/c['siglip_cache'],mmap_mode='r')[si],'f4');d/=np.linalg.norm(d,axis=-1,keepdims=True);s/=np.linalg.norm(s,axis=-1,keepdims=True);v=(np.concatenate([d,s],-1)/np.sqrt(2.)).astype('f4')
 frame=cleaned_geometry(assemble(ROOT/c['data_root'],'train')[0]);pooled={seed:np.empty((8964,11),dtype='i1') for seed in (42,43)};prob={seed:np.empty(8964) for seed in (42,43)};seen={seed:np.zeros(8964,bool) for seed in (42,43)};records=[]
 with np.load(out/'raw_cal_held_before_calibration_labels.npz',allow_pickle=False) as z:raw={k:z[k].copy() for k in z.files}
 for o,split in enumerate(splits):
  dev,cal,held=[list(map(str,split[k])) for k in ('dev_ids','cal_ids','held_ids')];ci=np.array([loc[x] for x in cal]);hi=np.array([loc[x] for x in held]);ycal=labels.loc[cal,TARGET_COLUMNS[-1]].to_numpy('i1')
  for seed in (42,43):
   ck=torch.load(ROOT/c['models']/f'outer{o}_seed{seed}.pt',map_location='cpu',weights_only=False);assert ck['outer_fold']==o and ck['seed']==seed and ck['training_ids']==dev and ck['calibration_ids']==cal and ck['held_ids']==held and ck['geometry_preprocessing']['fit_ids_sha256']==ids_sha(dev)
   m=FrozenViewHead(3840,766,targets=1,width=128);m.load_state_dict(ck['model']);gall=transform(frame,dev+cal+held,ck['geometry_preprocessing']);pc=predict(m,v[ci],gall[len(dev):len(dev)+len(cal)]);ph=predict(m,v[hi],gall[len(dev)+len(cal):]);
   replay_max=float(max(np.max(np.abs(pc-raw[f'o{o}_s{seed}_p_cal'])),np.max(np.abs(ph-raw[f'o{o}_s{seed}_p_held']))));assert replay_max<=1e-8,(o,seed,replay_max)
   t=float(optimize_f1_thresholds(ycal[:,None],pc[:,None])[0]);b=(ph>=t).astype('i1');final=base[hi].copy();final[:,-1]=b;pooled[seed][hi]=final;prob[seed][hi]=ph;seen[seed][hi]=1
   rr=next(x for x in primary['records'] if x['outer_fold']==o and x['seed']==seed);assert qstats(labels.iloc[hi][TARGET_COLUMNS[-1]].to_numpy('i1'),ph,b)['f1']==rr['quality']['f1'] and np.array_equal(final[:,:10],base[hi,:10]);records.append({'outer':o,'seed':seed,'checkpoint_sha256':sha(ROOT/c['models']/f'outer{o}_seed{seed}.pt'),'raw_replay_max_abs':replay_max,'raw_replay_tolerance':1e-8,'threshold_binary_metrics_exact':True,'ids_and_scaler_fit_exact':True})
 result={'status':'passed','baseline_score_exact':True,'held_union_exact_once':True,'records':records,'pooled':{}}
 y=labels.loc[all_ids,TARGET_COLUMNS].to_numpy('i1')
 for seed in (42,43):
  assert seen[seed].all() and np.array_equal(pooled[seed][:,:10],base[:,:10]);m=competition_score(y,pooled[seed]);assert m==primary['pooled'][str(seed) if str(seed) in primary['pooled'] else seed]['full_score'];result['pooled'][str(seed)]={'metrics':m,'score_delta':m['score']-c['baseline_score'],'quality':qstats(y[:,-1],prob[seed],pooled[seed][:,-1]),'bootstrap':boot(y[:,-1],base[:,-1],pooled[seed][:,-1],spec['bootstrap_replicates'],spec['bootstrap_seed']+seed),'defects10_exact':True}
 result['limitations']='Reused outer-fold history; conditional bootstrap over fixed predictions, no pristine validation.';(path.parent/'results.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);a=p.parse_args();main(a.config)
