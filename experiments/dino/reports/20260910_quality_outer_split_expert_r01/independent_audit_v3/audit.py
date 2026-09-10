import argparse,copy,hashlib,json,sys
from pathlib import Path
import numpy as np,pandas as pd,torch
from sklearn.metrics import average_precision_score,f1_score
ROOT=Path(__file__).resolve().parents[5];sys.path.insert(0,str(ROOT))
from src.config import TARGET_COLUMNS
from src.frozen_view_head import FrozenViewHead
from src.tabular_pipeline import assemble,cleaned_geometry
from src.calibration_thresholds import optimize_f1_thresholds
from src.metrics import competition_score

def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ids_sha(x):return hashlib.sha256('\n'.join(x).encode()).hexdigest()
def state_sha(s):return hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in s.values())).hexdigest()
def scaler_sha(s):return hashlib.sha256(b'\0'.join(['\n'.join(s['columns']).encode(),np.asarray(s['median']).tobytes(),np.asarray(s['mean']).tobytes(),np.asarray(s['std']).tobytes(),s['fit_ids_sha256'].encode()])).hexdigest()
def pred(m,v,g):
 m.eval();o=[]
 with torch.inference_mode():
  for i in range(0,len(v),64):o.append(torch.sigmoid(m(torch.from_numpy(v[i:i+64]),torch.from_numpy(g[i:i+64]))).cpu().numpy().reshape(-1))
 return np.concatenate(o).astype(np.float64)
def stats(y,p,b):
 y=np.asarray(y,np.uint8);b=np.asarray(b,np.uint8)
 return {'ap_raw':float(average_precision_score(y,p)),'f1':float(f1_score(y,b,zero_division=0)),'tp':int(((y==1)&(b==1)).sum()),'fp':int(((y==0)&(b==1)).sum()),'fn':int(((y==1)&(b==0)).sum()),'positives':int(y.sum()),'binary_positive':int(b.sum())}
def boot(y,a,b,n,seed):
 rng=np.random.default_rng(seed);d=[]
 for _ in range(n):
  i=rng.integers(0,len(y),len(y));d.append(10*(f1_score(y[i],b[i],zero_division=0)-f1_score(y[i],a[i],zero_division=0)))
 return {'replicates':n,'seed':seed,'ci95':np.quantile(d,[.025,.975]).tolist(),'mean':float(np.mean(d)),'conditional_on_fixed_predictions':True}
def main(specp):
 torch.set_num_threads(4)
 spec=json.loads(specp.read_text());cfgp=ROOT/spec['run_config'];cfg=json.loads(cfgp.read_text());out=ROOT/cfg['output']
 assert sha(cfgp)==spec['run_config_sha256'];assert sha(ROOT/'scripts/train_quality_outer_split_expert_r01.py')==spec['runner_sha256']
 for p,h in cfg['input_sha256'].items():assert sha(ROOT/p)==h,p
 primary=json.loads((out/'results.json').read_text());truns=json.loads((out/'training_runs_before_calibration.json').read_text());recipes=json.loads((out/'quality_threshold_recipes.json').read_text());splits=json.loads((ROOT/cfg['splits']).read_text())['outer_splits']
 lab=pd.read_csv(ROOT/cfg['labels'],dtype={'item_id':str});assert lab.item_id.is_unique and lab.item_id.notna().all();rawy=lab[TARGET_COLUMNS].to_numpy();assert np.isin(rawy,[0,1]).all();y=rawy.astype(np.int8);ids=lab.item_id.tolist();loc={x:i for i,x in enumerate(ids)}
 heldflat=[str(x) for s in splits for x in s['held_ids']];counts=pd.Series(heldflat).value_counts();assert len(heldflat)==8964 and set(heldflat)==set(ids) and (counts==1).all()
 with np.load(ROOT/cfg['evaluation_predictions'],allow_pickle=False) as z:assert np.array_equal(z['item_id'].astype(str),np.asarray(ids));assert np.array_equal(z['labels'],y);base=z['stack7_binary'].copy()
 assert np.isin(base,[0,1]).all();base=base.astype(np.uint8);bm=competition_score(y,base);assert bm==primary['baseline_score'] and bm['score']==cfg['baseline_score']
 def cache(cp,ip,w):
  ci=pd.read_csv(ROOT/ip,dtype={'item_id':str}).item_id.tolist();ix=pd.Index(ci).get_indexer(ids);assert (ix>=0).all();a=np.asarray(np.load(ROOT/cp,mmap_mode='r')[ix],dtype=np.float32);assert a.shape==(8964,6,w);n=np.linalg.norm(a,axis=-1,keepdims=True);return a/n
 d=cache(cfg['dino_cache'],cfg['dino_ids'],1536);s=cache(cfg['siglip_cache'],cfg['siglip_ids'],2304);v=(np.concatenate([d,s],axis=-1)/np.sqrt(2.0)).astype(np.float32,copy=False)
 frame=cleaned_geometry(assemble(ROOT/cfg['data_root'],'train')[0]);cols=json.loads((ROOT/cfg['geometry_preprocessing']).read_text())['columns'];assert len(cols)==766
 rawz=np.load(out/'raw_cal_held_before_calibration_labels.npz',allow_pickle=False);fz=np.load(out/'recipes_and_binaries_before_held_labels.npz',allow_pickle=False);pz=np.load(out/'pooled_spliced_predictions.npz',allow_pickle=False)
 assert np.array_equal(rawz['canonical_item_id'].astype(str),np.asarray(ids));assert np.array_equal(pz['item_id'].astype(str),np.asarray(ids))
 pooled={q:np.empty((8964,11),np.uint8) for q in (42,43)};pp={q:np.empty(8964,np.float64) for q in (42,43)};seen=np.zeros(8964,np.int16);recs=[]
 for outer,sp in enumerate(splits):
  dev,cal,held=[[str(x) for x in sp[k]] for k in ('dev_ids','cal_ids','held_ids')];assert not(set(dev)&set(cal) or set(dev)&set(held) or set(cal)&set(held));hi=np.array([loc[x] for x in held]);seen[hi]+=1
  rr=frame.loc[dev+cal+held,cols].replace([np.inf,-np.inf],np.nan).astype(float);fit=rr.iloc[:len(dev)];med=fit.median().fillna(0.);filled=rr.fillna(med);mean=filled.iloc[:len(dev)].mean();std=filled.iloc[:len(dev)].std(ddof=0).clip(lower=1e-6);g=np.clip((filled.to_numpy(np.float32)-mean.to_numpy(np.float32))/std.to_numpy(np.float32),-10,10).astype(np.float32);ci=np.array([loc[x] for x in cal]);
  for seed in (42,43):
   ckpath=ROOT/cfg['models']/f'outer{outer}_seed{seed}.pt';ck=torch.load(ckpath,map_location='cpu',weights_only=False);run=next(r for r in truns if r['outer_fold']==outer and r['seed']==seed);recipe=next(r for r in recipes if r['outer_fold']==outer and r['seed']==seed);record=next(r for r in primary['records'] if r['outer_fold']==outer and r['seed']==seed)
   assert ck['training_ids']==dev and ck['calibration_ids']==cal and ck['held_ids']==held;assert ck['config_sha256']==sha(cfgp)==primary['config_sha256'];assert sha(ckpath)==run['checkpoint_sha256'];assert ids_sha(dev)==run['training_ids_sha256']==ck['geometry_preprocessing']['fit_ids_sha256']
   sc=ck['geometry_preprocessing'];assert sc['columns']==cols;assert np.array_equal(sc['median'],med.to_numpy(np.float32));assert np.array_equal(sc['mean'],mean.to_numpy(np.float32));assert np.array_equal(sc['std'],std.to_numpy(np.float32));assert scaler_sha(sc)==run['geometry_scaler_sha256']
   qy=y[[loc[x] for x in dev],-1];pw=float(torch.tensor(np.sqrt((len(qy)-qy.sum())/max(qy.sum(),1)).clip(.75,6),dtype=torch.float32));assert ck['positive_weight']==pw
   torch.manual_seed(seed);np.random.seed(seed);init=FrozenViewHead(3840,766,targets=1,width=128);assert state_sha(init.state_dict())==ck['initial_sha256']==run['initial_sha256']
   gen=torch.Generator().manual_seed(seed);orders=[torch.randperm(len(dev),generator=gen).numpy().astype(np.int32) for _ in range(8)];op=out/f'outer{outer}_seed{seed}_orders.npz';oz=np.load(op);assert all(np.array_equal(oz[f'epoch{i+1}'],a) for i,a in enumerate(orders));assert sha(op)==ck['orders_sha256']==run['orders_sha256']
   m=FrozenViewHead(3840,766,targets=1,width=128);m.load_state_dict(ck['model']);pc=pred(m,v[ci],g[len(dev):len(dev)+len(cal)]);ph=pred(m,v[hi],g[len(dev)+len(cal):]);spc=rawz[f'o{outer}_s{seed}_p_cal'];sph=rawz[f'o{outer}_s{seed}_p_held'];assert np.array_equal(rawz[f'o{outer}_s{seed}_cal_id'].astype(str),np.asarray(cal));assert np.array_equal(rawz[f'o{outer}_s{seed}_held_id'].astype(str),np.asarray(held));assert np.array_equal(pc,spc) and np.array_equal(ph,sph)
   th=float(optimize_f1_thresholds(y[ci,-1,None],pc[:,None])[0]);assert th==recipe['recipe']['threshold'];qb=(ph>=th).astype(np.uint8);assert np.array_equal(fz[f'o{outer}_s{seed}_held_id'].astype(str),np.asarray(held));assert np.array_equal(qb,fz[f'o{outer}_s{seed}_quality_binary']);final=base[hi].copy();final[:,-1]=qb;assert np.array_equal(final,fz[f'o{outer}_s{seed}_spliced_binary']);assert stats(y[hi,-1],ph,qb)==record['quality'];assert competition_score(y[hi],final)==record['full_score'];assert competition_score(y[hi],base[hi])==record['baseline_score'];pooled[seed][hi]=final;pp[seed][hi]=ph;recs.append({'outer':outer,'seed':seed,'raw_replay_max_abs':0.0,'all_checks':True})
 assert (seen==1).all()
 result={'status':'passed','raw_replay_exact':True,'held_count_exactly_one':True,'baseline':bm,'records':recs,'pooled':{}}
 for seed in (42,43):
  assert np.array_equal(pooled[seed],pz[f'seed{seed}_pooled_binary']);assert np.array_equal(pp[seed],pz[f'seed{seed}_pooled_quality_raw']);assert np.array_equal(pooled[seed][:,:10],base[:,:10]);qm=stats(y[:,-1],pp[seed],pooled[seed][:,-1]);fm=competition_score(y,pooled[seed]);assert qm==primary['pooled'][str(seed)]['quality'];assert fm==primary['pooled'][str(seed)]['full_score'];result['pooled'][str(seed)]={'quality':qm,'full_score':fm,'delta':fm['score']-bm['score'],'bootstrap':boot(y[:,-1],base[:,-1],pooled[seed][:,-1],spec['bootstrap_replicates'],spec['bootstrap_seed']+seed)}
 (specp.parent/'results.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);main(ap.parse_args().config)
