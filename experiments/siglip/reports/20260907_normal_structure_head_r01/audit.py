import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import numpy as np,pandas as pd,torch
from src.config import TARGET_COLUMNS
from src.metrics import enforce_quality_consistency,optimize_quality_blend
from src.tabular_pipeline import assemble,cleaned_geometry,FeatureCleaner
P=Path(__file__).resolve().parent

def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def metric(y,p):
 tp=((y==1)&(p==1)).sum(0);fp=((y==0)&(p==1)).sum(0);fn=((y==1)&(p==0)).sum(0);f=np.divide(2*tp,2*tp+fp+fn,out=np.zeros(y.shape[1]),where=2*tp+fp+fn>0);weights=y[:,:-1].sum(0)/y[:,:-1].sum();return {'quality_f1':float(f[-1]),'artefacts_f1':float(f[:-1]@weights),'score':float(10*(f[-1]+f[:-1]@weights))},f,tp,fp,fn
cfg=json.loads((P/'config.json').read_text());r=json.loads((P/'results.json').read_text());z=np.load(P/'predictions.npz');prob=np.load(P/'probabilities.npz');split=np.load(cfg['splits']);labels=pd.read_csv(cfg['labels']).set_index('item_id');folds=pd.read_csv(cfg['folds']).set_index('item_id');ids=z['item_id'];y=labels.loc[ids,TARGET_COLUMNS].to_numpy(int)
assert len(set(ids))==len(ids)==3003 and (folds.loc[ids,'fold']==0).all();np.testing.assert_array_equal(y,z['y']);np.testing.assert_array_equal(prob['item_id'],ids);np.testing.assert_array_equal(np.load(cfg['baseline'])['item_id'],ids)
cache=np.load(cfg['extra_features']);allids=pd.read_csv(Path(cfg['cache'])/'train_ids.csv').item_id;fit=np.flatnonzero(folds.loc[allids,'fold'].to_numpy()!=0);assert len(fit)==5961;cache_audit=json.loads((Path(cfg['extra_features']).parent/'independent_audit.json').read_text());assert cache_audit['status']=='PASS' and cache_audit['features_sha256']==sha(cfg['extra_features'])==cfg['audited_extra_sha256'];assert cache['features'].shape==(8964,66) and np.isfinite(cache['features']).all();assert cache['feature_names'].tolist()==cfg['extra_feature_names']
geometry,_,_=assemble(Path('data/AIC_data'),'train');geometry=cleaned_geometry(geometry).loc[allids];selected=json.loads(Path(cfg['selection']).read_text())['columns'];cleaner=FeatureCleaner().fit(geometry.iloc[fit][selected]);geometry=cleaner.transform(geometry);median=geometry.iloc[fit].median().fillna(0);raw=geometry.fillna(median).to_numpy(np.float32);order=pd.Index(cache['item_id']).get_indexer(allids);combined=np.column_stack([raw,cache['features'][order].astype(np.float32)]);mean=combined[fit].mean(0);std=combined[fit].std(0).clip(1e-6)
out={};perlabel={};splitchecks=[];weights=np.r_[y[:,:-1].sum(0)/y[:,:-1].sum()*10,10.]
for seed in [42,43]:
 seen=np.zeros(len(y),int)
 for outer in range(3):
  cal=split[f'o{outer}_s{seed}_cal'];held=split[f'o{outer}_s{seed}_held'];assert np.isin(cal,np.arange(len(y))).all() and np.isin(held,np.arange(len(y))).all();assert len(set(cal))==len(cal) and len(set(held))==len(held) and not set(cal)&set(held);seen[held]+=1;splitchecks.append({'seed':seed,'outer':outer,'cal_rows':len(cal),'held_rows':len(held),'disjoint':True})
 assert (seen==1).all()
 for variant in ['zero_normal_control','normal_structure']:
  key=f'{variant}_s{seed}';pred=z[key];p=prob[key];assert p.shape==pred.shape==y.shape and np.isfinite(p).all() and ((p>=0)&(p<=1)).all() and np.isin(pred,[0,1]).all();m,*_=metric(y,pred);saved=next(row for row in r['runs'] if row['seed']==seed and row['variant']==variant)['metrics']
  for k,v in m.items():assert abs(v-saved[k])<1e-12
  for outer in range(3):
   cal=split[f'o{outer}_s{seed}_cal'];held=split[f'o{outer}_s{seed}_held'];record=next(row for row in r['per_outer'] if row['seed']==seed and row['variant']==variant and row['outer']==outer);alpha,rule,t,_=optimize_quality_blend(y[cal],p[cal]);assert alpha==record['alpha'] and rule==record['rule'];np.testing.assert_array_equal(t,np.asarray(record['thresholds'],np.float32));np.testing.assert_array_equal(pred[held],enforce_quality_consistency(p[held],alpha,rule)>=t)
  ck=torch.load(Path(cfg['models'])/(key+'.pt'),map_location='cpu',weights_only=False);assert ck['train_ids']==allids.iloc[fit].tolist() and ck['epochs']==8 and ck['zero_extra']==(variant=='zero_normal_control');np.testing.assert_array_equal(ck['mean'],mean);np.testing.assert_array_equal(ck['std'],std);np.testing.assert_array_equal(ck['raw_median'],median.to_numpy());assert ck['raw_geometry_columns']==cleaner.columns;out[key]=m
 a=metric(y,z[f'zero_normal_control_s{seed}']);b=metric(y,z[f'normal_structure_s{seed}']);perlabel[str(seed)]=[{'target':name,'support':int(y[:,j].sum()),'control_f1':float(a[1][j]),'relative_f1':float(b[1][j]),'delta_f1':float(b[1][j]-a[1][j]),'score_weight':float(weights[j]),'score_delta_contribution':float(weights[j]*(b[1][j]-a[1][j])),'control_fp':int(a[3][j]),'relative_fp':int(b[3][j]),'control_fn':int(a[4][j]),'relative_fn':int(b[4][j])} for j,name in enumerate(TARGET_COLUMNS)]
 assert abs(sum(row['score_delta_contribution'] for row in perlabel[str(seed)])-(b[0]['score']-a[0]['score']))<1e-12
script=Path('scripts/normal_structure_head_probe.py');assert sha(script)==r['script_sha256'];(P/'runner_snapshot.py').write_bytes(script.read_bytes());assert sha(P/'config.json')==r['config_sha256']
result={'status':'PASS','ids_exact':True,'held_fold':0,'held_rows':3003,'fit_rows':5961,'cache_audit_status':'PASS','cache_sha256':cache_audit['features_sha256'],'per_object_cache_no_reference_fields':True,'checkpoint_train_ids_exact_all_four':True,'checkpoint_fit_only_scalers_exact_all_four':True,'independent_confusion_count_metrics':out,'calibration_reoptimized_from_cal_only_all12_exact':True,'held_prediction_replay_all12_exact':True,'split_checks':splitchecks,'each_query_held_once_per_seed':True,'relative_minus_control':{str(s):out[f'normal_structure_s{s}']['score']-out[f'zero_normal_control_s{s}']['score'] for s in [42,43]},'runner_snapshot_matches_execution_hash':True,'limits':['Model fitting excludes originalfold0. Calibration uses disjoint subsets of originalfold0, not an external calibration fold.','Historical feature selection and campaign reuse prevent pristine holdout interpretation.','Bootstrap intervals from results are conditional on saved models/calibration; not independently rerun here.'],'audit_sha256':sha(__file__)}
(P/'independent_audit.json').write_text(json.dumps(result,indent=2)+'\n');(P/'per_label_comparison.json').write_text(json.dumps(perlabel,indent=2)+'\n');print(json.dumps(result,indent=2));print('contributions',[(s,[(a['target'],round(a['score_delta_contribution'],6)) for a in rows]) for s,rows in perlabel.items()])
