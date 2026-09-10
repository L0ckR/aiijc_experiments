"""Independent, fail-closed CPU completion audit for nested Stack7 distillation."""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.metrics import average_precision_score
ROOT=Path(__file__).resolve().parents[5];sys.path.insert(0,str(ROOT))
from src.block_calibration_v2 import fit_block_calibration_v2,apply_block_calibration_v2
from src.config import TARGET_COLUMNS
from src.frozen_view_head_v2 import FrozenViewHeadV2
from src.shaded_siglip_kd_residual_head import ShadedSiglipKDResidualHead
from src.metrics import enforce_quality_consistency
from src.nested_seven_contract import ids_sha256,validate_plan
from src.tabular_pipeline import FeatureCleaner,assemble,cleaned_geometry
ARMS=('zero','shaded');SEEDS=(42,43)
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ids(path):return pd.read_csv(path,dtype={'item_id':str},usecols=['item_id']).item_id.astype(str).tolist()
def same_scaler(a,b):
 assert set(a)==set(b)
 for k in a:
  if k in ('median','mean','std'):assert np.array_equal(np.asarray(a[k]),np.asarray(b[k])),k
  else:assert a[k]==b[k],k
def geometry(root,fit,predict):
 allids=fit+predict;frame=cleaned_geometry(assemble(Path(root),'train')[0]).loc[allids];cl=FeatureCleaner().fit(frame.iloc[:len(fit)]);z=cl.transform(frame);med=z.iloc[:len(fit)].median().fillna(0);filled=z.fillna(med).astype(np.float32);mean=filled.iloc[:len(fit)].mean().to_numpy(np.float32);std=filled.iloc[:len(fit)].std(ddof=0).to_numpy(np.float32).clip(1e-6);x=np.clip((filled.to_numpy(np.float32)-mean)/std,-10,10).astype(np.float32);assert np.isfinite(x).all();return x,{'columns':list(cl.columns),'median':med.to_numpy(np.float32),'mean':mean,'std':std,'dropped':cl.dropped,'fit_ids_sha256':ids_sha256(fit),'kind':'all_cleaned_fit_only'}
def orders(seed,n):
 g=torch.Generator().manual_seed(seed);return [torch.randperm(n,generator=g).numpy().astype(np.int32) for _ in range(40)]
def predict(state,v,g,s,enabled):
 m=ShadedSiglipKDResidualHead(g.shape[1],256);m.load_state_dict(state,strict=True);m.eval();o=[]
 with torch.inference_mode():
  for i in range(0,len(v),64):
   tv=torch.from_numpy(np.array(v[i:i+64],np.float32,copy=True));tg=torch.from_numpy(np.array(g[i:i+64],np.float32,copy=True));ts=torch.from_numpy(np.array(s[i:i+64],np.float32,copy=True));o.append(torch.sigmoid(m(tv,tg,ts,enabled)).numpy())
 p=np.concatenate(o).astype(np.float64);assert p.shape==(len(v),11) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all();return p
def teacher_t2(p):
 q=np.clip(np.asarray(p,np.float64),1e-5,1-1e-5);return (1/(1+np.exp(-np.log(q/(1-q))/2))).astype(np.float32)
def manual(y,b):
 assert b.dtype==np.int8 and np.isin(b,(0,1)).all() and np.isin(y,(0,1)).all();y=y.astype(bool);q=b.astype(bool);tp=(y&q).sum(0);fp=((~y)&q).sum(0);fn=(y&(~q)).sum(0);d=2*tp+fp+fn;f=np.divide(2*tp,d,out=np.zeros(11),where=d>0);support=y[:,:10].sum(0);score={'quality_f1':float(f[10]),'artefacts_f1':float(f[:10]@support/support.sum())};score['score']=10*(score['quality_f1']+score['artefacts_f1']);return score,f,tp,fp,fn
def bootstrap(y,a,b,fold,n,seed):
 r=np.random.default_rng(seed);values=[]
 for _ in range(n):
  take=np.concatenate([r.choice(np.flatnonzero(fold==k),int((fold==k).sum()),replace=True) for k in range(3)]);values.append(manual(y[take],b[take])[0]['score']-manual(y[take],a[take])[0]['score'])
 return {'replicates':n,'bootstrap_seed':seed,'mean':float(np.mean(values)),'ci95':np.quantile(values,[.025,.975]).tolist(),'stratified_by_outer':True,'conditional_fixed_predictions':True}
def metric(y,raw,b,recipe,recon=None):
 s,f,tp,fp,fn=manual(y,b);r=enforce_quality_consistency(raw,recipe['quality']['alpha'],recipe['quality']['rule']) if recon is None else recon
 return s,f,tp,fp,fn,average_precision_score(y,raw,average=None),average_precision_score(y,r,average=None)
def gate(out):
 names=('original_kd_lineage_before_calibration.json','raw_all_twelve_before_calibration_labels.npz','training_runs_before_calibration.json','raw_complete_before_calibration_labels.json','calibration_recipes.json','recipes_binaries_before_held_labels.npz','recipes_complete_before_held_labels.json','predictions.npz','results.json')
 if not all((out/n).is_file() for n in names):raise RuntimeError('producer not terminal')
 r=json.loads((out/'results.json').read_text());assert r['status']=='completed' and r['fits']==12;return r
def main(sp):
 spec=json.loads(sp.read_text());cp=ROOT/spec['producer_config'];cfg=json.loads(cp.read_text());out=ROOT/cfg['output'];res=gate(out);assert sha(cp)==spec['producer_config_sha256'] and sha(ROOT/spec['producer_source'])==spec['producer_source_sha256'];assert spec['producer_results_sha256'] and sha(out/'results.json')==spec['producer_results_sha256'];assert res['config_sha256']==sha(cp) and res['input_sha256']==cfg['input_sha256']
 torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
 for p,h in cfg['input_sha256'].items():assert sha(ROOT/p)==h,p
 plan=json.loads((ROOT/cfg['splits']).read_text());validate_plan(plan);allids=ids(ROOT/cfg['labels']);assert allids==plan['item_ids'] and len(allids)==8964
 # Validate the pinned original KD teacher, predictions, records, and audited result.
 oldres=json.loads((ROOT/cfg['old_results']).read_text());oldruns=json.loads((ROOT/cfg['old_runs']).read_text())
 assert oldres['status']=='completed' and oldres['training_runs']==oldruns
 oldaudit=json.loads((ROOT/cfg['old_independent_audit']).read_text());assert oldaudit['status']=='passed'
 with np.load(ROOT/cfg['old_teacher'],allow_pickle=False) as tz:
  for outer in plan['outer_splits']:
   no=outer['outer'];dev=outer['dev_ids'];assert tz[f'o{no}_item_id'].astype(str).tolist()==dev
   prob=tz[f'o{no}_teacher_probability'];t=tz[f'o{no}_teacher_target_t2'];assert prob.dtype==np.float64 and prob.shape==(len(dev),11) and np.isfinite(prob).all();assert t.dtype==np.float32 and t.shape==(len(dev),11) and np.isfinite(t).all() and np.array_equal(t,teacher_t2(prob))
 with np.load(ROOT/cfg['old_predictions'],allow_pickle=False) as opz:
  oldpred={k:opz[k].copy() for k in opz.files}
  assert opz['pooled_item_id'].astype(str).tolist()==allids
  for outer in plan['outer_splits']:assert opz[f'o{outer["outer"]}_item_id'].astype(str).tolist()==outer['cal_ids']+outer['held_ids']
 expected_old={(o['outer'],seed,arm) for o in plan['outer_splits'] for seed in SEEDS for arm in ('hard','stack7_kd')}
 oldindex={(r['outer'],r['seed'],r['arm']):r for r in oldruns};assert set(oldindex)==expected_old
 rawp=out/'raw_all_twelve_before_calibration_labels.npz';binp=out/'recipes_binaries_before_held_labels.npz';recipesp=out/'calibration_recipes.json';runs=json.loads((out/'training_runs_before_calibration.json').read_text());assert len(runs)==12;rawstage=json.loads((out/'raw_complete_before_calibration_labels.json').read_text());binstage=json.loads((out/'recipes_complete_before_held_labels.json').read_text());assert rawstage['status']==binstage['status']=='completed' and rawstage['zero_exact_original_kd'] is True and rawstage['raw_sha256']==binstage['raw_sha256']==res['raw_sha256']==sha(rawp) and binstage['binaries_sha256']==res['binaries_sha256']==sha(binp) and binstage['recipes_sha256']==res['recipes_sha256']==sha(recipesp)
 assert rawstage['runs_sha256']==sha(out/'training_runs_before_calibration.json') and rawstage['lineage_sha256']==sha(out/'original_kd_lineage_before_calibration.json') and rawstage['config_sha256']==binstage['config_sha256']==sha(cp) and runs==res['training_runs'] and json.loads((out/'original_kd_lineage_before_calibration.json').read_text())==res['original_kd_lineage']
 recipes={(x['outer'],x['arm'],x['seed']):x['recipe'] for x in json.loads(recipesp.read_text())};assert len(recipes)==12
 cacheids=ids(ROOT/cfg['siglip_ids']);ix=pd.Index(cacheids).get_indexer(allids);assert (ix>=0).all();views=np.asarray(np.load(ROOT/cfg['siglip_cache'],mmap_mode='r')[ix],np.float32);assert views.shape==(8964,6,2304) and np.isfinite(views).all();sids=ids(ROOT/cfg['shaded_ids']);six=pd.Index(sids).get_indexer(allids);assert (six>=0).all();shaded=np.asarray(np.load(ROOT/cfg['shaded_cache'],mmap_mode='r')[six],np.float32);assert shaded.shape==(8964,6,2048) and np.isfinite(shaded).all();norm=np.linalg.norm(shaded,axis=-1,keepdims=True);assert (norm>0).all();shaded=(shaded/norm).astype(np.float32);where={x:i for i,x in enumerate(allids)};replayed={};savedbin={}
 with np.load(rawp,allow_pickle=False) as rz,np.load(binp,allow_pickle=False) as bz,np.load(out/'predictions.npz',allow_pickle=False) as pz:
  assert rz['item_id'].astype(str).tolist()==bz['item_id'].astype(str).tolist()==allids
  for outer in plan['outer_splits']:
   no=outer['outer'];dev,cal,held=outer['dev_ids'],outer['cal_ids'],outer['held_ids'];ev=cal+held;assert rz[f'o{no}_item_id'].astype(str).tolist()==ev;g,sc=geometry(ROOT/cfg['data_root'],dev,ev);take=np.asarray([where[x] for x in dev+ev]);v=views[take][len(dev):];ss=shaded[take][len(dev):];ge=g[len(dev):]
   for seed in SEEDS:
    expected=orders(seed,len(dev));op=Path(cfg['old_orders'][f'o{no}_seed{seed}']);rr=[x for x in runs if x['outer']==no and x['seed']==seed];assert len(rr)==2 and all(x['orders_sha256']==sha(op) for x in rr)
    with np.load(op,allow_pickle=False) as oz:assert oz.files==[f'epoch{i+1}' for i in range(40)] and all(np.array_equal(oz[f'epoch{i+1}'],expected[i]) for i in range(40))
    tag=f'o{no}_seed{seed}';initial=Path(cfg['old_initial'][tag]);init=torch.load(initial,map_location='cpu',weights_only=False);assert sha(initial)==cfg['old_initial_sha256'][tag];oldpair=[oldindex[no,seed,a] for a in ('hard','stack7_kd')];assert all(x['initial_sha256']==sha(initial) and x['orders_sha256']==sha(op) and x['training_ids_sha256']==ids_sha256(dev) and x['calibration_ids_sha256']==ids_sha256(cal) and x['held_ids_sha256']==ids_sha256(held) for x in oldpair);ref=torch.load(Path(cfg['old_geometry_checkpoint'][tag]),map_location='cpu',weights_only=False);assert sha(Path(cfg['old_geometry_checkpoint'][tag]))==cfg['old_geometry_checkpoint_sha256'][tag] and ref['arm']=='hard' and ref['outer']==no and ref['seed']==seed;same_scaler(ref['geometry_preprocessing'],sc);torch.manual_seed(seed);rebuilt=FrozenViewHeadV2(2304,g.shape[1],targets=11,width=256).state_dict();assert set(init)==set(rebuilt) and all(torch.equal(init[k],rebuilt[k]) for k in init)
    for arm in ARMS:
     rec=next(x for x in rr if x['arm']==arm);expected_ck=spec['checkpoint_sha256'].get(f'o{no}_{arm}_seed{seed}');assert expected_ck and expected_ck==rec['checkpoint_sha256'];ck=torch.load(ROOT/rec['checkpoint'],map_location='cpu',weights_only=False);assert sha(ROOT/rec['checkpoint'])==rec['checkpoint_sha256'] and ck['outer']==no and ck['seed']==seed and ck['arm']==arm and ck['epochs']==40 and ck['config_sha256']==sha(cp) and ck['orders_sha256']==sha(op) and ck['training_ids']==dev and ck['calibration_ids']==cal and ck['held_ids']==held and rec['training_ids_sha256']==ids_sha256(dev) and rec['calibration_ids_sha256']==ids_sha256(cal) and rec['held_ids_sha256']==ids_sha256(held) and ck['geometry_fit_ids_sha256']==rec['geometry_fit_ids_sha256']==ids_sha256(dev) and ck['updates']==sum((len(dev)+63)//64 for _ in range(40)) and ck['initial_sha256']==sha(initial) and ck['teacher_inputs_sha256']==sha(ROOT/cfg['old_teacher']) and ck['shaded_cache_sha256']==sha(ROOT/cfg['shaded_cache']) and ck['shaded_l2_per_view'] is True and ck['enabled']==(arm=='shaded');same_scaler(ck['geometry_preprocessing'],sc);key=f'o{no}_{arm}_seed{seed}';p=predict(ck['model'],v,ge,ss,arm=='shaded');assert np.array_equal(p,rz[key+'_raw']) and rec['cpu_replay_max_abs']==0;binary=apply_block_calibration_v2(p,p[:,:10],recipes[no,arm,seed]);assert binary.dtype==np.int8 and np.isin(binary,(0,1)).all() and np.array_equal(binary,bz[key+'_binary']);assert np.array_equal(pz[key+'_raw'],p) and np.array_equal(pz[key+'_binary'],binary);assert arm!='zero' or (np.array_equal(p,oldpred[f'o{no}_stack7_kd_seed{seed}_raw']) and np.array_equal(binary,oldpred[f'o{no}_stack7_kd_seed{seed}_binary']));replayed[no,arm,seed]=p;savedbin[no,arm,seed]=binary
  assert pz['pooled_item_id'].astype(str).tolist()==allids
  # Labels enter only after all teacher/raw/checkpoint/recipe/binary gates pass.
  labels=pd.read_csv(ROOT/cfg['labels'],dtype={'item_id':str}).set_index('item_id');pooled_y=[];poolids=[];poolfold=[];pieces={s:{a:[] for a in ARMS} for s in SEEDS};piecesr={s:{a:[] for a in ARMS} for s in SEEDS};piecesb={s:{a:[] for a in ARMS} for s in SEEDS}
  for outer in plan['outer_splits']:
   no=outer['outer'];cal,held=outer['cal_ids'],outer['held_ids'];yc0=labels.loc[cal,TARGET_COLUMNS].to_numpy();yh0=labels.loc[held,TARGET_COLUMNS].to_numpy();assert np.isin(yc0,(0,1)).all() and np.isin(yh0,(0,1)).all();yc,yh=yc0.astype(np.int8),yh0.astype(np.int8)
   for seed in SEEDS:
    row=res['per_outer'][f'o{no}'][str(seed)]
    for arm in ARMS:
     p=replayed[no,arm,seed];recipe=fit_block_calibration_v2(yc,p[:len(cal)],p[:len(cal),:10]);assert recipe==recipes[no,arm,seed];b=savedbin[no,arm,seed][len(cal):];q=recipe['quality'];recon=enforce_quality_consistency(p[len(cal):],q['alpha'],q['rule']);vals=metric(yh,p[len(cal):],b,recipe,recon);stored=row[arm];assert all(abs(vals[0][k]-stored['score'][k])<=1e-12 for k in vals[0]) and np.array_equal(vals[1],stored['f1']) and np.array_equal(vals[2],stored['tp']) and np.array_equal(vals[3],stored['fp']) and np.array_equal(vals[4],stored['fn']) and np.array_equal(vals[5],stored['raw_ap']) and np.array_equal(vals[6],stored['reconciled_ap']);pieces[seed][arm].append(p[len(cal):]);piecesr[seed][arm].append(recon);piecesb[seed][arm].append(b)
    prod=next(x for x in res['comparisons'] if x.get('outer')==no and x['seed']==seed);assert abs(prod['score_delta']-(row['shaded']['score']['score']-row['zero']['score']['score']))<=1e-12 and abs(prod['quality_f1_delta']-(row['shaded']['score']['quality_f1']-row['zero']['score']['quality_f1']))<=1e-12 and abs(prod['weighted_defect_f1_delta']-(row['shaded']['score']['artefacts_f1']-row['zero']['score']['artefacts_f1']))<=1e-12
   pooled_y.append(yh);poolids+=held;poolfold += [no]*len(held)
  y=np.concatenate(pooled_y);fold=np.asarray(poolfold,np.int8);poolmap={x:i for i,x in enumerate(poolids)};order=np.asarray([poolmap[x] for x in allids]);assert len(poolmap)==8964 and np.array_equal(pz['pooled_outer_fold'],fold[order]);comparisons=[]
  for seed in SEEDS:
   scores={}
   for arm in ARMS:
    pr=np.concatenate(pieces[seed][arm]);re=np.concatenate(piecesr[seed][arm]);bi=np.concatenate(piecesb[seed][arm]);key=f'pooled_oof_{arm}_seed{seed}';assert np.array_equal(pz[key+'_raw'],pr[order]) and np.array_equal(pz[key+'_reconciled'],re[order]) and np.array_equal(pz[key+'_binary'],bi[order]);vals=metric(y,pr,bi,None,re);stored=res['pooled_outer_held'][str(seed)][arm];assert all(abs(vals[0][k]-stored['score'][k])<=1e-12 for k in vals[0]) and np.array_equal(vals[1],stored['f1']) and np.array_equal(vals[2],stored['tp']) and np.array_equal(vals[3],stored['fp']) and np.array_equal(vals[4],stored['fn']) and np.array_equal(vals[5],stored['raw_ap']) and np.array_equal(vals[6],stored['reconciled_ap']);scores[arm]=vals[0]
   prod=next(x for x in res['comparisons'] if x.get('pooled_outer_held') and x['seed']==seed);assert abs(prod['score_delta']-(scores['shaded']['score']-scores['zero']['score']))<=1e-12 and abs(prod['quality_f1_delta']-(scores['shaded']['quality_f1']-scores['zero']['quality_f1']))<=1e-12 and abs(prod['weighted_defect_f1_delta']-(scores['shaded']['artefacts_f1']-scores['zero']['artefacts_f1']))<=1e-12;ci=bootstrap(y,np.concatenate(piecesb[seed]['zero']),np.concatenate(piecesb[seed]['shaded']),fold,spec['bootstrap_replicates'],spec['bootstrap_seed']+seed);assert prod['bootstrap_reps']==spec['bootstrap_replicates'] and prod['bootstrap_seed']==spec['bootstrap_seed']+seed and np.allclose(ci['ci95'],prod['score_delta_ci95'],rtol=0,atol=1e-12);comparisons.append({'training_seed':seed,'score_delta':scores['shaded']['score']-scores['zero']['score'],'quality_f1_delta':scores['shaded']['quality_f1']-scores['zero']['quality_f1'],'weighted_defect_f1_delta':scores['shaded']['artefacts_f1']-scores['zero']['artefacts_f1'],'paired_bootstrap':ci})
 (sp.parent/'results.json').write_text(json.dumps({'status':'passed','teacher_dev_arrays_verified':3,'original_kd_runs_verified':12,'zero_raw_binary_exact':True,'all_twelve_raw_exact':True,'all_twelve_binary_exact':True,'comparisons':comparisons,'limitations':['The pinned original Stack7 teacher is meta-in-sample on each outer dev.','Outer folds are reused development data; inference was audited without refitting.']},indent=2,allow_nan=False)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);main(p.parse_args().config)
