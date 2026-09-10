"""Independent CPU outcome audit for the conditional seven-expert router."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np,pandas as pd,torch
from sklearn.metrics import average_precision_score
ROOT=Path(__file__).resolve().parents[5];sys.path.insert(0,str(ROOT))
from src.calibration_thresholds import optimize_f1_thresholds
from src.config import TARGET_COLUMNS
from src.expert_router_inputs_r01 import load_inputs
from src.nested_seven_contract import ids_sha256
ARMS=('global','score_only','context');SEEDS=(42,43);D=2468
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def js(p):return json.loads(Path(p).read_text())
def ah(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def close(a,b):
 if isinstance(a,dict):assert set(a)==set(b);return all(close(a[k],b[k]) for k in a)
 if isinstance(a,list):assert len(a)==len(b);return all(close(x,y) for x,y in zip(a,b))
 if isinstance(a,(float,np.floating)):assert abs(float(a)-float(b))<=1e-12;return True
 assert a==b;return True
def standardize(x,n):
 v=np.asarray(x);assert v.dtype==np.float64 and v.shape==(8964,D) and np.isfinite(v).all();z=v.astype(np.float32);med=np.median(z[:n],axis=0).astype(np.float32);std=z[:n].std(0,dtype=np.float64).astype(np.float32);std[std<1e-6]=1.;return np.clip((z-med)/std,-10,10).astype(np.float32),{'input_dim':D,'clip':10.,'median':med,'std':std,'fit_rows':n}
def same_scaler(a,b):
 assert set(a)==set(b)
 for k in a:
  if k in ('median','std'):assert np.array_equal(np.asarray(a[k]),np.asarray(b[k])),k
  else:assert a[k]==b[k],k
def context(x,arm):
 z=x.copy()
 if arm=='global':z.fill(0)
 elif arm=='score_only':z[:,77:]=0
 else:assert arm=='context'
 return z
def route(state,x,e):
 assert set(state)=={'linear.weight','linear.bias'};w=state['linear.weight'].detach().cpu();b=state['linear.bias'].detach().cpu();assert w.shape==(7,D) and b.shape==(7,)
 logits=torch.nn.functional.linear(torch.from_numpy(np.asarray(x,np.float32)),w,b);weights=torch.softmax(logits,1).numpy().astype(np.float64);assert np.isfinite(weights).all() and (weights>=0).all() and np.allclose(weights.sum(1),1,rtol=0,atol=1e-6)
 ee=np.asarray(e,np.float64);idx=np.argmax(weights,1).astype(np.int64);hard=ee[np.arange(len(ee)),idx];soft=np.clip(((weights/weights.sum(1,keepdims=True))*ee).sum(1),ee.min(1),ee.max(1));assert np.array_equal(hard,ee[np.arange(len(ee)),idx]) and (soft>=ee.min(1)-1e-15).all() and (soft<=ee.max(1)+1e-15).all();return weights,idx,hard,soft
def qstats(y,p,b):
 y=np.asarray(y,np.int8);b=np.asarray(b,np.int8);assert y.shape==p.shape==b.shape and np.isin(y,(0,1)).all() and b.dtype==np.int8 and np.isin(b,(0,1)).all();tp=int(((y==1)&(b==1)).sum());fp=int(((y==0)&(b==1)).sum());fn=int(((y==1)&(b==0)).sum());f=2*tp/max(2*tp+fp+fn,1);q=np.clip(p,1e-5,1-1e-5);return {'f1':f,'ap':float(average_precision_score(y,p)) if y.sum() else 0.,'logloss':float(-(y*np.log(q)+(1-y)*np.log1p(-q)).mean()),'tp':tp,'fp':fp,'fn':fn}
def fullscore(y,b):
 y=np.asarray(y,bool);b=np.asarray(b,bool);tp=(y&b).sum(0);fp=((~y)&b).sum(0);fn=(y&(~b)).sum(0);f=np.divide(2*tp,2*tp+fp+fn,out=np.zeros(11),where=(2*tp+fp+fn)>0);support=y[:,:10].sum(0);a=float(f[:10]@support/support.sum());return {'quality_f1':float(f[10]),'artefacts_f1':a,'score':10*(float(f[10])+a)}
def rstats(w,idx):
 sort=np.sort(w,axis=1);return {'hard_selection_counts':np.bincount(idx,minlength=7).astype(int).tolist(),'mean_entropy':float((-(w*np.log(np.clip(w,1e-12,1))).sum(1)).mean()),'mean_margin':float((sort[:,-1]-sort[:,-2]).mean())}
def bootstrap(y,a,b,fold,seed):
 g=np.random.default_rng(seed);groups=[np.flatnonzero(fold==i) for i in range(3)];v=[]
 def f(t,z):
  tp=np.count_nonzero((t==1)&(z==1));fp=np.count_nonzero((t==0)&(z==1));fn=np.count_nonzero((t==1)&(z==0));return 2*tp/max(2*tp+fp+fn,1)
 for _ in range(2000):
  k=np.concatenate([g.choice(x,len(x),replace=True) for x in groups]);v.append(f(y[k],a[k])-f(y[k],b[k]))
 ci=np.quantile(v,[.025,.975]);return {'bootstrap_reps':2000,'bootstrap_seed':seed,'quality_f1_delta_ci95':ci.tolist(),'score_delta_ci95':(10*ci).tolist()}
def terminal(out):
 names=('inputs_before_labels.json','raw_all_eighteen_before_calibration_labels.npz','training_runs_before_calibration.json','analytic_global_expert_before_calibration.json','raw_complete_before_calibration_labels.json','recipes_binaries_before_held_labels.npz','calibration_recipes.json','recipes_complete_before_held_labels.json','predictions.npz','results.json')
 assert all((out/n).is_file() for n in names);r=js(out/'results.json');assert r['status']=='completed' and r['fits']==18;return r
def main(sp):
 if (sp.parent/'results.json').exists():raise FileExistsError('immutable audit output')
 s=js(sp);cp=ROOT/s['producer_config'];c=js(cp);out=ROOT/c['output'];res=terminal(out);acsha=sha(sp);assert s['audit_source_sha256'] and sha(__file__)==s['audit_source_sha256'] and sha(cp)==s['producer_config_sha256'] and sha(ROOT/s['producer_source'])==s['producer_source_sha256'] and s['producer_results_sha256'] and sha(out/'results.json')==s['producer_results_sha256'] and res['config_sha256']==sha(cp) and res['input_sha256']==c['input_sha256'] and sha(out/'predictions.npz')==s['predictions_sha256']
 x=load_inputs(c);assert x['sources']==['siglip_current','dino_current','stat_current','convnext_base','convnext_run_a','convnext_geometry','convnext_run_b'];torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
 inp=js(out/'inputs_before_labels.json');assert inp['sources']==x['sources'] and inp['config_sha256']==sha(cp) and len(inp['outers'])==3
 runs=js(out/'training_runs_before_calibration.json');runix={(r['outer'],r['seed'],r['arm']):r for r in runs};assert len(runs)==18 and set(runix)==set((o,a,b) for o in range(3) for a in SEEDS for b in ARMS)
 rawp=out/'raw_all_eighteen_before_calibration_labels.npz';binp=out/'recipes_binaries_before_held_labels.npz';recp=out/'calibration_recipes.json';anap=out/'analytic_global_expert_before_calibration.json';runp=out/'training_runs_before_calibration.json';rawstage=js(out/'raw_complete_before_calibration_labels.json');binstage=js(out/'recipes_complete_before_held_labels.json');frozen={p:sha(p) for p in (out/'inputs_before_labels.json',rawp,binp,recp,anap,runp)}
 assert rawstage=={'status':'completed','raw_sha256':sha(rawp),'runs_sha256':sha(runp),'analytic_sha256':sha(anap),'fits':18,'config_sha256':sha(cp)} and binstage=={'status':'completed','raw_sha256':sha(rawp),'binaries_sha256':sha(binp),'recipes_sha256':sha(recp),'config_sha256':sha(cp)} and res['raw_sha256']==sha(rawp) and res['binaries_sha256']==sha(binp) and res['recipes_sha256']==sha(recp)
 recipes={(r['outer'],r['name']):r for r in js(recp)};assert len(recipes)==39;analytic={r['outer']:r for r in js(anap)};assert set(analytic)=={0,1,2};replay={};saved={};allids=x['plan']['item_ids']
 with np.load(rawp,allow_pickle=False) as rz,np.load(binp,allow_pickle=False) as bz,np.load(out/'predictions.npz',allow_pickle=False) as pz:
  assert pz['item_id'].astype(str).tolist()==allids and pz['labels'].shape==(8964,11) and pz['outer_fold'].shape==(8964,)
  for o in x['outers']:
   no=o['outer'];dev,cal,held=o['dev_ids'],o['cal_ids'],o['held_ids'];nd=len(dev);nch=len(cal)+len(held);standard,sc=standardize(o['features'],nd);row=next(q for q in inp['outers'] if q['outer']==no);assert row['dev_ids']==dev and row['cal_ids']==cal and row['held_ids']==held and row['feature_sha256']==ah(o['features']) and row['expert_quality_sha256']==ah(o['expert_quality'])
   for seed in SEEDS:
    op=out/f'o{no}_seed{seed}_orders.npz';ip=Path(c['models'])/f'o{no}_initial_seed{seed}.pt';assert sha(op)==s['orders_sha256'][f'o{no}_seed{seed}'] and sha(ip)==s['initial_sha256'][f'o{no}_seed{seed}'];initial=torch.load(ip,map_location='cpu',weights_only=False);assert set(initial)=={'linear.weight','linear.bias'} and all(torch.count_nonzero(v)==0 for v in initial.values());g=torch.Generator().manual_seed(seed)
    with np.load(op,allow_pickle=False) as oz:
     assert oz.files==[f'epoch{i+1}' for i in range(40)]
     for i in range(40):assert np.array_equal(oz[f'epoch{i+1}'],torch.randperm(nd,generator=g).numpy().astype(np.int32))
    for arm in ARMS:
     rr=runix[no,seed,arm];ckp=Path(rr['checkpoint']);assert sha(ckp)==rr['checkpoint_sha256']==s['checkpoint_sha256'][f'o{no}_{arm}_seed{seed}'] and rr['cpu_replay_exact'] is True and rr['updates']==640 and rr['training_ids_sha256']==ids_sha256(dev) and rr['calibration_ids_sha256']==ids_sha256(cal) and rr['held_ids_sha256']==ids_sha256(held) and rr['initial_sha256']==sha(ip) and rr['orders_sha256']==sha(op)
     ck=torch.load(ckp,map_location='cpu',weights_only=False);assert set(ck)=={'model','outer','seed','arm','epochs','updates','training_ids','calibration_ids','held_ids','training_ids_sha256','calibration_ids_sha256','held_ids_sha256','preprocessing','initial_sha256','orders_sha256','source_order','config_sha256'} and ck['outer']==no and ck['seed']==seed and ck['arm']==arm and ck['epochs']==40 and ck['updates']==640 and ck['training_ids']==dev and ck['calibration_ids']==cal and ck['held_ids']==held and ck['training_ids_sha256']==ids_sha256(dev) and ck['calibration_ids_sha256']==ids_sha256(cal) and ck['held_ids_sha256']==ids_sha256(held) and ck['initial_sha256']==sha(ip) and ck['orders_sha256']==sha(op) and ck['source_order']==x['sources'] and ck['config_sha256']==sha(cp);same_scaler(ck['preprocessing'],sc)
     assert (arm!='global' or torch.count_nonzero(ck['model']['linear.weight'])==0) and (arm!='score_only' or torch.count_nonzero(ck['model']['linear.weight'][:,77:])==0)
     ctx=context(standard,arm);assert (arm!='global' or np.array_equal(ctx,np.zeros_like(ctx))) and (arm!='score_only' or np.array_equal(ctx[:,77:],np.zeros_like(ctx[:,77:])))
     w,idx,hard,soft=route(ck['model'],ctx[nd:],o['expert_quality'][nd:]);key=f'o{no}_{arm}_seed{seed}';assert np.array_equal(w,rz[key+'_weights']) and np.array_equal(idx,rz[key+'_hard_index']) and np.array_equal(hard,rz[key+'_hard_raw']) and np.array_equal(soft,rz[key+'_soft_raw']);assert np.array_equal(w,pz[key+'_weights']) and np.array_equal(idx,pz[key+'_hard_index']) and np.array_equal(hard,pz[key+'_hard_raw']) and np.array_equal(soft,pz[key+'_soft_raw']);replay[no,seed,arm]=(w,idx,hard,soft)
   best=analytic[no]['expert_index'];assert best==int(np.argmin(analytic[no]['mean_dev_bce'])) and np.array_equal(rz[f'o{no}_analytic_raw'],o['expert_quality'][nd:,best]) and np.array_equal(pz[f'o{no}_analytic_raw'],rz[f'o{no}_analytic_raw'])
  # Labels enter only after every checkpoint/raw replay and all 39 saved recipes/binaries exist.
  labels=pd.read_csv(ROOT/c['labels'],dtype={'item_id':str}).set_index('item_id');per={};global_y=np.empty((8964,11),np.int8);fold=np.empty(8964,np.int8);names=['baseline','analytic',*[f'{a}_seed{s}_{k}' for s in SEEDS for a in ARMS for k in ('hard','soft')]];gb={n:x['baseline_binary'].copy() for n in names};gp={n:np.empty(8964,np.float64) for n in names}
  for o in x['outers']:
   no=o['outer'];dev,cal,held=o['dev_ids'],o['cal_ids'],o['held_ids'];nd=len(dev);nc=len(cal);pos=o['held_positions'];yc0=labels.loc[cal,TARGET_COLUMNS].to_numpy();yh0=labels.loc[held,TARGET_COLUMNS].to_numpy();assert np.isin(yc0,(0,1)).all() and np.isin(yh0,(0,1)).all();yc,yh=yc0.astype(np.int8),yh0.astype(np.int8);global_y[pos]=yh;fold[pos]=no;gp['baseline'][pos]=o['baseline_held_q'][:,-1];row={'baseline':qstats(yh[:,-1],gp['baseline'][pos],x['baseline_binary'][pos,-1])}
   devp=np.asarray(o['expert_quality'][:nd],np.float64);clip=np.clip(devp,1e-5,1-1e-5);devy=labels.loc[dev,TARGET_COLUMNS].to_numpy();assert np.isin(devy,(0,1)).all();mean_bce=-(devy[:,-1,None]*np.log(clip)+(1-devy[:,-1,None])*np.log1p(-clip)).mean(0);assert np.array_equal(mean_bce,np.asarray(analytic[no]['mean_dev_bce'])) and analytic[no]['dev_ids_sha256']==ids_sha256(dev) and analytic[no]['expert_index']==int(np.argmin(mean_bce))
   local=['analytic',*[f'{a}_seed{s}_{k}' for s in SEEDS for a in ARMS for k in ('hard','soft')]]
   for name in local:
    if name=='analytic':raw=rz[f'o{no}_analytic_raw'];idx=np.full(len(raw),analytic[no]['expert_index'],np.int64);w=None
    else:a,st,k=name.rsplit('_',2);seed=int(st[4:]);w,idx,hard,soft=replay[no,seed,a];raw=hard if k=='hard' else soft
    expected=float(optimize_f1_thresholds(yc[:,-1:],raw[:nc,None])[0]);recipe=recipes[no,name];assert recipe=={'outer':no,'name':name,'quality_threshold':expected,'calibration_ids_sha256':ids_sha256(cal),'held_ids_sha256':ids_sha256(held)};bits=(raw>=expected).astype(np.int8);assert np.array_equal(bits,bz[f'o{no}_{name}_binary']) and np.array_equal(bits,pz[f'o{no}_{name}_binary']);gp[name][pos]=raw[nc:];gb[name][pos,-1]=bits[nc:];q=qstats(yh[:,-1],raw[nc:],bits[nc:]);q['full_score']=fullscore(yh,gb[name][pos]);q['rescued_errors']=int(((x['baseline_binary'][pos,-1]!=yh[:,-1])&(bits[nc:]==yh[:,-1])).sum());q['lost_errors']=int(((x['baseline_binary'][pos,-1]==yh[:,-1])&(bits[nc:]!=yh[:,-1])).sum());
    if w is not None:q['routing']=rstats(w[nc:],idx[nc:])
    assert close(q,res['per_outer'][str(no)][name]);row[name]=q
   assert close(row['baseline'],res['per_outer'][str(no)]['baseline']);per[str(no)]=row
  assert np.array_equal(pz['labels'],global_y) and np.array_equal(pz['outer_fold'],fold);base=fullscore(global_y,gb['baseline']);assert abs(base['score']-14.252818100693684)<=1e-12;pooled={}
  for name in names:
   assert np.array_equal(pz[name+'_full_binary'],gb[name]) and np.array_equal(pz[name+'_quality_raw'],gp[name]);q=qstats(global_y[:,-1],gp[name],gb[name][:,-1]);q['full_score']=fullscore(global_y,gb[name]);q['score_delta_vs_stack7']=q['full_score']['score']-base['score'];q['rescued_errors']=int(((gb['baseline'][:,-1]!=global_y[:,-1])&(gb[name][:,-1]==global_y[:,-1])).sum());q['lost_errors']=int(((gb['baseline'][:,-1]==global_y[:,-1])&(gb[name][:,-1]!=global_y[:,-1])).sum());assert close(q,res['pooled_quality'][name]);pooled[name]=q
  comparisons=[]
  for seed in SEEDS:
   for cand,basekey in ((f'context_seed{seed}_hard','baseline'),(f'context_seed{seed}_hard',f'score_only_seed{seed}_hard'),(f'score_only_seed{seed}_hard',f'global_seed{seed}_hard'),(f'context_seed{seed}_soft','baseline')):
    prod=res['comparisons'][len(comparisons)];assert prod['seed']==seed and prod['comparison']==f'{cand}-{basekey}';delta=pooled[cand]['f1']-pooled[basekey]['f1'];ci=bootstrap(global_y[:,-1],gb[cand][:,-1],gb[basekey][:,-1],fold,20260910+seed+len(comparisons));assert abs(prod['quality_f1_delta']-delta)<=1e-12 and abs(prod['score_delta']-10*delta)<=1e-12 and ci=={k:prod[k] for k in ci};comparisons.append(prod)
 for p,h in c['input_sha256'].items():assert sha(ROOT/p)==h,p
 for rr in runs:
  key=f"o{rr['outer']}_{rr['arm']}_seed{rr['seed']}";assert sha(rr['checkpoint'])==s['checkpoint_sha256'][key]
 for no in range(3):
  for seed in SEEDS:
   key=f'o{no}_seed{seed}';assert sha(out/f'{key}_orders.npz')==s['orders_sha256'][key] and sha(Path(c['models'])/f'o{no}_initial_seed{seed}.pt')==s['initial_sha256'][key]
 assert all(sha(p)==h for p,h in frozen.items()) and sha(out/'results.json')==s['producer_results_sha256'] and sha(out/'predictions.npz')==s['predictions_sha256'] and sha(cp)==s['producer_config_sha256'] and sha(ROOT/s['producer_source'])==s['producer_source_sha256'] and sha(__file__)==s['audit_source_sha256'] and sha(sp)==acsha
 (sp.parent/'results.json').write_text(json.dumps({'status':'passed','audit_source_sha256':s['audit_source_sha256'],'audit_config_sha256':acsha,'producer_source_sha256':s['producer_source_sha256'],'producer_config_sha256':s['producer_config_sha256'],'producer_results_sha256':s['producer_results_sha256'],'all_eighteen_checkpoint_replays_exact':True,'all_thirty_six_raw_binary_replays_exact':True,'parent_stack7_score':base['score'],'comparisons':comparisons,'limitations':['Conditional on reused nested development splits and fixed parent experts.','Only quality is routed; ten parent Stack7 defect bits remain exact.']},indent=2,allow_nan=False)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);main(p.parse_args().config)
