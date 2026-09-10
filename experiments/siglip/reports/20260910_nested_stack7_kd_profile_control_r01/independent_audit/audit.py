"""Independent CPU completion audit for the profile-permuted KD control."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np,pandas as pd,torch
from sklearn.metrics import average_precision_score
ROOT=Path(__file__).resolve().parents[5];sys.path.insert(0,str(ROOT))
from src.block_calibration_v2 import fit_block_calibration_v2,apply_block_calibration_v2
from src.config import TARGET_COLUMNS
from src.frozen_view_head_v2 import FrozenViewHeadV2
from src.metrics import enforce_quality_consistency
from src.nested_seven_contract import ids_sha256,validate_plan
from src.tabular_pipeline import FeatureCleaner,assemble,cleaned_geometry
SEEDS=(42,43);OLD=('hard','stack7_kd');CONTROL='profile_permuted_kd'
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ids(p):return pd.read_csv(p,dtype={'item_id':str},usecols=['item_id']).item_id.astype(str).tolist()
def same_scaler(a,b):
 assert set(a)==set(b)
 for k in a:
  if k in ('median','mean','std'):assert np.array_equal(np.asarray(a[k]),np.asarray(b[k])),k
  else:assert a[k]==b[k],k
def geometry(root,fit,predict):
 frame=cleaned_geometry(assemble(Path(root),'train')[0]).loc[fit+predict];cl=FeatureCleaner().fit(frame.iloc[:len(fit)]);z=cl.transform(frame);med=z.iloc[:len(fit)].median().fillna(0);v=z.fillna(med).astype(np.float32);mean=v.iloc[:len(fit)].mean().to_numpy(np.float32);std=v.iloc[:len(fit)].std(ddof=0).to_numpy(np.float32).clip(1e-6);x=np.clip((v.to_numpy(np.float32)-mean)/std,-10,10).astype(np.float32);return x,{'columns':list(cl.columns),'median':med.to_numpy(np.float32),'mean':mean,'std':std,'dropped':cl.dropped,'fit_ids_sha256':ids_sha256(fit),'kind':'all_cleaned_fit_only'}
def predict(state,v,g):
 m=FrozenViewHeadV2(2304,g.shape[1],targets=11,width=256);m.load_state_dict(state,strict=True);m.eval();out=[]
 with torch.inference_mode():
  for i in range(0,len(v),64):out.append(torch.sigmoid(m(torch.from_numpy(np.array(v[i:i+64],np.float32,copy=True)),torch.from_numpy(np.array(g[i:i+64],np.float32,copy=True)))).numpy())
 p=np.concatenate(out).astype(np.float64);assert p.shape==(len(v),11) and np.isfinite(p).all();return p
def manual(y,b):
 assert b.dtype==np.int8 and np.isin(y,(0,1)).all() and np.isin(b,(0,1)).all();y=y.astype(bool);b=b.astype(bool);tp=(y&b).sum(0);fp=((~y)&b).sum(0);fn=(y&(~b)).sum(0);d=2*tp+fp+fn;f=np.divide(2*tp,d,out=np.zeros(11),where=d>0);support=y[:,:10].sum(0);s={'quality_f1':float(f[10]),'artefacts_f1':float(f[:10]@support/support.sum())};s['score']=10*(s['quality_f1']+s['artefacts_f1']);return s,f,tp,fp,fn
def metrics(y,p,b,recipe,recon=None):
 s,f,tp,fp,fn=manual(y,b);r=enforce_quality_consistency(p,recipe['quality']['alpha'],recipe['quality']['rule']) if recon is None else recon;return s,f,tp,fp,fn,average_precision_score(y,p,average=None),average_precision_score(y,r,average=None)
def bootstrap(y,c,b,fold,n,seed):
 rng=np.random.default_rng(seed);vals=[]
 for _ in range(n):
  take=np.concatenate([rng.choice(np.flatnonzero(fold==o),int((fold==o).sum()),replace=True) for o in range(3)]);vals.append(manual(y[take],c[take])[0]['score']-manual(y[take],b[take])[0]['score'])
 return {'replicates':n,'bootstrap_seed':seed,'mean':float(np.mean(vals)),'ci95':np.quantile(vals,[.025,.975]).tolist(),'stratified_by_outer':True,'conditional_fixed_predictions':True}
def gate(out):
 req=('profile_permuted_teacher_before_fit.npz','profile_permutation_manifest.json','raw_all_six_before_calibration_labels.npz','training_runs_before_calibration.json','raw_complete_before_calibration_labels.json','calibration_recipes.json','recipes_binaries_before_held_labels.npz','recipes_complete_before_held_labels.json','predictions.npz','results.json')
 if not all((out/x).is_file() for x in req):raise RuntimeError('producer not terminal')
 r=json.loads((out/'results.json').read_text());assert r['status']=='completed' and r['fits']==6;return r
def main(sp):
 spec=json.loads(sp.read_text());cp=ROOT/spec['producer_config'];cfg=json.loads(cp.read_text());out=ROOT/cfg['output'];res=gate(out);assert sha(ROOT/spec['producer_source'])==spec['producer_source_sha256'] and sha(cp)==spec['producer_config_sha256'] and spec['producer_results_sha256'] and sha(out/'results.json')==spec['producer_results_sha256'] and res['config_sha256']==sha(cp)
 torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
 for p,h in cfg['input_sha256'].items():assert sha(ROOT/p)==h,p
 assert res['input_sha256']==cfg['input_sha256'];oldres=json.loads((ROOT/cfg['old_results']).read_text());oldruns=json.loads((ROOT/cfg['old_runs']).read_text());oldaudit=json.loads((ROOT/cfg['old_independent_audit']).read_text());assert oldres['status']=='completed' and oldres['fits']==12 and oldruns==oldres['training_runs'] and oldaudit['status']=='passed' and oldaudit['all_twelve_raw_exact'] and oldaudit['all_twelve_binary_exact']
 plan=json.loads((ROOT/cfg['splits']).read_text());validate_plan(plan);allids=ids(ROOT/cfg['labels']);assert allids==plan['item_ids'] and len(allids)==8964;labels=pd.read_csv(ROOT/cfg['labels'],dtype={'item_id':str}).set_index('item_id')
 manifest=json.loads((out/'profile_permutation_manifest.json').read_text());assert manifest==res['permutation'] and manifest['status']=='completed' and manifest['permutation_sha256']==sha(out/'profile_permuted_teacher_before_fit.npz') and manifest['config_sha256']==sha(cp);records={x['outer']:x for x in manifest['records']};assert set(records)=={0,1,2};donor_hash={};profile_summary=[]
 with np.load(out/'profile_permuted_teacher_before_fit.npz',allow_pickle=False) as pm,np.load(ROOT/cfg['old_teacher'],allow_pickle=False) as teacher:
  for outer in plan['outer_splits']:
   no=outer['outer'];dev=outer['dev_ids'];y0=labels.loc[dev,TARGET_COLUMNS].to_numpy();assert np.isin(y0,(0,1)).all();y=y0.astype(np.uint16);profile=(y*(np.uint16(1)<<np.arange(11,dtype=np.uint16))).sum(1);donorids=pm[f'o{no}_donor_item_id'].astype(str).tolist();loc={x:i for i,x in enumerate(dev)};donor=np.asarray([loc[x] for x in donorids],dtype=np.int64);rng=np.random.default_rng(20260910+no);expected=np.empty(len(dev),np.int64);groups=[]
   for code in np.unique(profile):
    members=np.flatnonzero(profile==code);shuffled=rng.permutation(members);expected[shuffled]=np.roll(shuffled,-1) if len(shuffled)>1 else shuffled;groups.append(members)
   assert np.array_equal(donor,expected) and np.array_equal(np.sort(donor),np.arange(len(dev)));donor_hash[no]=hashlib.sha256(donor.tobytes()).hexdigest();counts=np.bincount(profile,minlength=2048);assert pm[f'o{no}_item_id'].astype(str).tolist()==dev and np.array_equal(y,y[donor]) and not np.any((donor==np.arange(len(dev)))&(counts[profile]>1));t2=teacher[f'o{no}_teacher_target_t2'];permuted=pm[f'o{no}_profile_permuted_teacher_t2'];assert np.array_equal(permuted,t2[donor]);rec=records[no];single=sum(len(x)==1 for x in groups);assert rec['seed']==20260910+no and rec['profile_count']==len(groups) and rec['singleton_profiles']==single and rec['non_singleton_fixed_points']==0 and rec['ids_sha256']==ids_sha256(dev) and rec['teacher_t2_sha256']==hashlib.sha256(t2.tobytes()).hexdigest() and rec['permuted_teacher_t2_sha256']==hashlib.sha256(permuted.tobytes()).hexdigest();profile_summary.append({'outer':no,'singleton_row_fraction':single/len(dev),'deranged_row_fraction':1-single/len(dev)})
 rawp=out/'raw_all_six_before_calibration_labels.npz';binp=out/'recipes_binaries_before_held_labels.npz';recipep=out/'calibration_recipes.json';runs=json.loads((out/'training_runs_before_calibration.json').read_text());rawstage=json.loads((out/'raw_complete_before_calibration_labels.json').read_text());binstage=json.loads((out/'recipes_complete_before_held_labels.json').read_text());assert runs==res['training_runs'] and len(runs)==6 and rawstage['status']==binstage['status']=='completed' and rawstage['raw_sha256']==binstage['raw_sha256']==res['raw_sha256']==sha(rawp) and rawstage['runs_sha256']==sha(out/'training_runs_before_calibration.json') and rawstage['permutation_sha256']==sha(out/'profile_permuted_teacher_before_fit.npz') and rawstage['config_sha256']==binstage['config_sha256']==sha(cp) and binstage['binaries_sha256']==res['frozen_sha256']==sha(binp) and binstage['recipes_sha256']==res['recipes_sha256']==sha(recipep)
 recipes={(x['outer'],x['seed']):x['recipe'] for x in json.loads(recipep.read_text())};assert len(recipes)==6;cacheids=ids(ROOT/cfg['siglip_ids']);ix=pd.Index(cacheids).get_indexer(allids);assert (ix>=0).all();views=np.asarray(np.load(ROOT/cfg['siglip_cache'],mmap_mode='r')[ix],np.float32);assert views.shape==(8964,6,2304) and np.isfinite(views).all();where={x:i for i,x in enumerate(allids)};newraw={};newbin={}
 with np.load(rawp,allow_pickle=False) as rz,np.load(binp,allow_pickle=False) as bz,np.load(ROOT/cfg['old_predictions'],allow_pickle=False) as old,np.load(out/'predictions.npz',allow_pickle=False) as pz:
  assert bz['item_id'].astype(str).tolist()==allids and old['pooled_item_id'].astype(str).tolist()==allids and pz['pooled_item_id'].astype(str).tolist()==allids
  for outer in plan['outer_splits']:
   no=outer['outer'];dev,cal,held=outer['dev_ids'],outer['cal_ids'],outer['held_ids'];ev=cal+held;assert rz[f'o{no}_item_id'].astype(str).tolist()==ev and old[f'o{no}_item_id'].astype(str).tolist()==ev;g,sc=geometry(ROOT/cfg['data_root'],dev,ev);take=np.asarray([where[x] for x in dev+ev]);v=views[take][len(dev):];ge=g[len(dev):]
   for seed in SEEDS:
    init=ROOT/cfg['old_initial'][f'o{no}_seed{seed}'];orderp=ROOT/cfg['old_orders'][f'o{no}_seed{seed}'];oldckp=ROOT/cfg['old_geometry_checkpoint'][f'o{no}_seed{seed}'];oldrec=next(x for x in oldruns if x['outer']==no and x['seed']==seed and ROOT/x['checkpoint']==oldckp);assert oldrec['arm'] in OLD and sha(init)==cfg['old_initial_sha256'][f'o{no}_seed{seed}']==oldrec['initial_sha256'] and sha(orderp)==cfg['old_orders_sha256'][f'o{no}_seed{seed}']==oldrec['orders_sha256'] and sha(oldckp)==cfg['old_geometry_checkpoint_sha256'][f'o{no}_seed{seed}']==oldrec['checkpoint_sha256'];rec=next(x for x in runs if x['outer']==no and x['seed']==seed);ck=torch.load(ROOT/rec['checkpoint'],map_location='cpu',weights_only=False);oldck=torch.load(oldckp,map_location='cpu',weights_only=False);assert oldck['outer']==no and oldck['seed']==seed and oldck['arm']==oldrec['arm'] and oldck['training_ids']==dev and oldck['calibration_ids']==cal and oldck['held_ids']==held;assert sha(ROOT/rec['checkpoint'])==rec['checkpoint_sha256'] and ck['outer']==no and ck['seed']==seed and ck['arm']==CONTROL and ck['epochs']==40 and ck['updates']==rec['updates']==40*((len(dev)+63)//64) and ck['training_ids']==dev and ck['calibration_ids']==cal and ck['held_ids']==held and rec['training_ids_sha256']==ids_sha256(dev) and rec['calibration_ids_sha256']==ids_sha256(cal) and rec['held_ids_sha256']==ids_sha256(held) and ck['initial_sha256']==rec['initial_sha256']==sha(init) and ck['orders_sha256']==rec['orders_sha256']==sha(orderp) and ck['permutation_sha256']==donor_hash[no] and ck['config_sha256']==sha(cp);same_scaler(ck['geometry_preprocessing'],sc);same_scaler(ck['geometry_preprocessing'],oldck['geometry_preprocessing']);p=predict(ck['model'],v,ge);key=f'o{no}_{CONTROL}_seed{seed}';assert rec['cpu_replay_max_abs']==0 and np.array_equal(p,rz[key+'_raw']) and np.array_equal(pz[key+'_raw'],p);b=apply_block_calibration_v2(p,p[:,:10],recipes[no,seed]);assert b.dtype==np.int8 and np.isin(b,(0,1)).all() and np.array_equal(b,bz[key+'_binary']) and np.array_equal(pz[key+'_binary'],b);newraw[no,seed]=p;newbin[no,seed]=b
  # Held labels only after all six raw and frozen-binary checks.
  oldrecipes={(x['outer'],x['seed'],x['arm']):x['recipe'] for x in json.loads((ROOT/cfg['old_recipes']).read_text())};poolids=[];fold=[];ys=[];blocks={a:{s:[] for s in SEEDS} for a in (*OLD,CONTROL)};rawblocks={a:{s:[] for s in SEEDS} for a in (*OLD,CONTROL)};reblocks={a:{s:[] for s in SEEDS} for a in (*OLD,CONTROL)}
  for outer in plan['outer_splits']:
   no=outer['outer'];cal,held=outer['cal_ids'],outer['held_ids'];yc0=labels.loc[cal,TARGET_COLUMNS].to_numpy();yh0=labels.loc[held,TARGET_COLUMNS].to_numpy();assert np.isin(yc0,(0,1)).all() and np.isin(yh0,(0,1)).all();yc,yh=yc0.astype(np.int8),yh0.astype(np.int8);n=len(cal)
   for seed in SEEDS:
    stored=res['per_outer'][f'o{no}'][str(seed)];recipe=fit_block_calibration_v2(yc,newraw[no,seed][:n],newraw[no,seed][:n,:10]);assert recipe==recipes[no,seed]
    for arm in (*OLD,CONTROL):
     key=f'o{no}_{arm}_seed{seed}';p=newraw[no,seed][n:] if arm==CONTROL else old[key+'_raw'][n:];b=newbin[no,seed][n:] if arm==CONTROL else old[key+'_binary'][n:];rr=recipe if arm==CONTROL else oldrecipes[no,seed,arm];re=enforce_quality_consistency(p,rr['quality']['alpha'],rr['quality']['rule']);vals=metrics(yh,p,b,rr,re);sm=stored[arm];assert all(abs(vals[0][k]-sm['score'][k])<=1e-12 for k in vals[0]) and np.array_equal(vals[1],sm['f1']) and np.array_equal(vals[2],sm['tp']) and np.array_equal(vals[3],sm['fp']) and np.array_equal(vals[4],sm['fn']) and np.array_equal(vals[5],sm['raw_ap']) and np.array_equal(vals[6],sm['reconciled_ap']);oldsm=oldres['per_outer_seed'][f'o{no}_seed{seed}'][arm] if arm in OLD else sm;assert arm==CONTROL or oldsm==sm;blocks[arm][seed].append(b);rawblocks[arm][seed].append(p);reblocks[arm][seed].append(re)
   ys.append(yh);poolids+=held;fold += [no]*len(held)
  y=np.concatenate(ys);fold=np.asarray(fold,np.int8);poolmap={x:i for i,x in enumerate(poolids)};order=np.asarray([poolmap[x] for x in allids]);assert len(poolmap)==8964 and np.array_equal(pz['pooled_outer_fold'],fold[order]);comparisons=[]
  for seed in SEEDS:
   score={}
   for arm in (*OLD,CONTROL):
    p=np.concatenate(rawblocks[arm][seed]);re=np.concatenate(reblocks[arm][seed]);b=np.concatenate(blocks[arm][seed]);key=f'pooled_oof_{arm}_seed{seed}';assert np.array_equal(pz[key+'_raw'],p[order]) and np.array_equal(pz[key+'_reconciled'],re[order]) and np.array_equal(pz[key+'_binary'],b[order]);vals=metrics(y,p,b,{},re);sm=res['pooled_outer_held'][str(seed)][arm];assert all(abs(vals[0][k]-sm['score'][k])<=1e-12 for k in vals[0]) and np.array_equal(vals[1],sm['f1']) and np.array_equal(vals[2],sm['tp']) and np.array_equal(vals[3],sm['fp']) and np.array_equal(vals[4],sm['fn']) and np.array_equal(vals[5],sm['raw_ap']) and np.array_equal(vals[6],sm['reconciled_ap']);oldsm=oldres['pooled_outer_held'][f'seed{seed}'][arm] if arm in OLD else sm;assert arm==CONTROL or oldsm==sm;score[arm]=vals[0]
   for cand,base,label in (('stack7_kd',CONTROL,'trueKD-permutedKD'),(CONTROL,'hard','permutedKD-hard')):
    prod=next(x for x in res['comparisons'] if x['seed']==seed and x['comparison']==label);delta={k:score[cand][k]-score[base][k] for k in ('score','quality_f1','artefacts_f1')};assert abs(prod['score_delta']-delta['score'])<=1e-12 and abs(prod['quality_f1_delta']-delta['quality_f1'])<=1e-12 and abs(prod['weighted_defect_f1_delta']-delta['artefacts_f1'])<=1e-12;comparisons.append({'training_seed':seed,'comparison':label,'score_delta':delta['score'],'quality_f1_delta':delta['quality_f1'],'weighted_defect_f1_delta':delta['artefacts_f1'],'paired_bootstrap':bootstrap(y,np.concatenate(blocks[cand][seed]),np.concatenate(blocks[base][seed]),fold,spec['bootstrap_replicates'],spec['bootstrap_seed']+seed+(0 if cand=='stack7_kd' else 100))})
 (sp.parent/'results.json').write_text(json.dumps({'status':'passed','all_six_raw_exact':True,'all_six_binary_exact':True,'profile_maps_exact':True,'profile_summary':profile_summary,'comparisons':comparisons,'limitations':['The permutation preserves exact full-11 label profiles and therefore retains profile supervision.','Outer folds are reused development data; fixed predictions only.']},indent=2,allow_nan=False)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);main(p.parse_args().config)
