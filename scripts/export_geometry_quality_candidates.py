"""Export fixed 10% geom2 quality candidates while preserving production defects."""
from __future__ import annotations
import argparse,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd,torch
from src.block_calibration_v2 import fit_block_calibration_v2,apply_block_calibration_v2
from src.config import TARGET_COLUMNS,SUBMISSION_COLUMNS

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def csvp(path,ids):
 d=pd.read_csv(path,dtype={'item_id':str}).set_index('item_id');
 if not d.index.is_unique or not set(ids)<=set(d.index):raise ValueError('source IDs '+str(path))
 a=d.loc[ids,['p_'+x for x in TARGET_COLUMNS]].to_numpy(float)
 if not np.isfinite(a).all() or np.any((a<0)|(a>1)):raise ValueError('source probability '+str(path))
 return a
def validate_packages(oof,full,fold0_ids,test_ids,arm_keys):
 oid=oof['item_id'].astype(str);fid=full['item_id'].astype(str)
 if len(oid)!=8964 or len(np.unique(oid))!=8964:raise ValueError('OOF ID contract')
 if len(fid)!=669 or len(np.unique(fid))!=669 or set(fid)!=set(test_ids):raise ValueError('full test ID contract')
 op=pd.Index(oid).get_indexer(fold0_ids);tp=pd.Index(fid).get_indexer(test_ids)
 if (op<0).any() or not np.all(np.asarray(oof['fold'])[op]==0) or (tp<0).any():raise ValueError('package ID alignment')
 for arm,mapping in arm_keys.items():
  for seed in (42,43):
   ok=f"{mapping['oof']}_oof_{seed}";tk=f"{mapping['full']}_test_{seed}"
   if ok not in oof.files or tk not in full.files:raise ValueError(f'actual schema key missing: {arm}/{seed}')
   for value,shape in ((oof[ok],(8964,11)),(full[tk],(669,11))):
    value=np.asarray(value)
    if value.shape!=shape or not np.isfinite(value).all() or np.any((value<0)|(value>1)):raise ValueError(f'probability contract: {arm}/{seed}')
 return op,tp
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True,type=Path);a=ap.parse_args();c=json.loads(a.config.read_text());out=Path(c['output'])
 if (out/'results.json').exists():raise FileExistsError('fresh export required')
 for p,h in c['input_sha256'].items():
  if sha(p)!=h:raise ValueError('hash '+p)
 labels=pd.read_csv(c['labels'],dtype={'item_id':str}).set_index('item_id');folds=pd.read_csv(c['folds'],dtype={'item_id':str}).set_index('item_id');ids=labels.index[folds.loc[labels.index,'fold'].to_numpy()==0]
 y=labels.loc[ids,TARGET_COLUMNS].to_numpy(np.int8);old=[csvp(p,ids) for p in c['validation_sources']];qbase=.5*old[0]+.5*old[1];dbase=.45*old[0][:,:10]+.45*old[1][:,:10]+.1*old[2][:,:10]
 oof=np.load(c['oof_predictions'],allow_pickle=False);full=np.load(c['full_predictions'],allow_pickle=False)
 testids=pd.read_csv(c['test_ids'],dtype={'item_id':str}).item_id.to_numpy(str)
 if len(testids)!=669 or len(np.unique(testids))!=669:raise ValueError('authoritative test IDs')
 op,tp=validate_packages(oof,full,ids,testids,c['arm_keys']);meta=json.loads(Path(c['full_results']).read_text())
 expected_train=set(labels.index.astype(str));runs=meta.get('runs',[])
 for arm in ('geom2','global_geom2'):
  for seed in (42,43):
   rr=[r for r in runs if r.get('arm')==arm and r.get('seed')==seed]
   if len(rr)!=1 or rr[0].get('training_rows')!=8964:raise ValueError('full run summary')
   state=torch.load(rr[0]['checkpoint'],map_location='cpu',weights_only=False)
   training_ids=list(map(str,state.get('training_ids',[])))
   if sha(rr[0]['checkpoint'])!=rr[0]['checkpoint_sha256'] or state.get('arm')!=arm or state.get('seed')!=seed or state.get('held_fold') is not None or set(state.get('training_folds',[]))!={0,1,2} or len(training_ids)!=8964 or len(set(training_ids))!=8964 or set(training_ids)!=expected_train:raise ValueError('full checkpoint lineage')
 oldtest=[csvp(p,testids) for p in c['test_sources']];qt=.5*oldtest[0]+.5*oldtest[1]
 best=pd.read_csv(c['best_submission'],dtype={'item_id':str}).set_index('item_id');
 if not best.index.is_unique or set(best.index)!=set(testids):raise ValueError('best submission IDs')
 defect=best.loc[testids,SUBMISSION_COLUMNS[:10]].to_numpy(np.int8);saved={'item_id':testids};records=[];out.mkdir(parents=True,exist_ok=True)
 for arm in ('geom2','global_geom2'):
  om=c['arm_keys'][arm]['oof'];fm=c['arm_keys'][arm]['full'];po=.5*np.asarray(oof[f'{om}_oof_42'][op],float)+.5*np.asarray(oof[f'{om}_oof_43'][op],float);pt=.5*np.asarray(full[f'{fm}_test_42'][tp],float)+.5*np.asarray(full[f'{fm}_test_43'][tp],float)
  qo=.9*qbase+.1*po; qtest=.9*qt+.1*pt;recipe=fit_block_calibration_v2(y,qo,dbase);dummy=np.zeros((len(testids),10));quality=apply_block_calibration_v2(qtest,dummy,recipe)[:,-1]
  binary=np.column_stack([defect,quality]);frame=pd.DataFrame(binary,columns=SUBMISSION_COLUMNS);frame.insert(0,'item_id',testids);path=out/f'candidate_{arm}_quality10.csv';frame.to_csv(path,index=False)
  if not np.array_equal(binary[:,:10],defect):raise AssertionError('defects changed')
  saved[f'{arm}_raw_quality']=qtest;saved[f'{arm}_quality_binary']=quality
  records.append({'arm':arm,'weight':.1,'recipe':recipe,'submission':str(path),'submission_sha256':sha(path),'quality_changes_vs_best':int(np.count_nonzero(quality!=best.loc[testids,SUBMISSION_COLUMNS[-1]].to_numpy(np.int8))),'defects_exact_best':True})
 np.savez_compressed(out/'quality_components.npz',**saved)
 (out/'best_lb_reference.csv').write_bytes(Path(c['best_submission']).read_bytes())
 (out/'results.json').write_text(json.dumps({'status':'completed','records':records,'full_checkpoint_lineage_exact':True,'source_sha256':{'runner':sha(__file__),'config':sha(a.config),**{p:sha(p) for p in c['input_sha256']}},'note':'Fixed 10% exploratory quality-only candidates. Defect binaries copied exactly from best stat10 submission. Reused fold0 calibration; no LB claim.'},indent=2)+'\n')
if __name__=='__main__':main()
