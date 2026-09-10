"""Read-only same-held comparison: historical 1553 versus large-5461 DINO depth arms."""
from __future__ import annotations
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,f1_score
from src.config import TARGET_COLUMNS
from src.metrics import competition_score
ROOT=Path('experiments/dino/reports')
SMALL=ROOT/'20260910_dino_dense_depth_screen_r01'; EXT=ROOT/'20260910_dino_dense_depth_extended_r01'; LARGE=ROOT/'20260910_dino_dense_depth_large_r01'
MANIFEST=Path('experiments/siglip/reports/siglip_quality_rank_control/manifest.json'); LABELS=Path('data/AIC_data/train.csv'); FOLDS=Path('experiments/baseline_and_other/models/models/folds.csv')
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load_npz(p):
 with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def metrics(y,p,b):
 f=f1_score(y,b,average=None,zero_division=0);support=y[:,:10].sum(0);weights=support/support.sum();contrib=np.r_[10*weights*f[:10],10*f[10]]
 return {'score':competition_score(y,b),'raw_ap':average_precision_score(y,p,average=None).tolist(),'label_f1':f.tolist(),'tp':((y==1)&(b==1)).sum(0).astype(int).tolist(),'fp':((y==0)&(b==1)).sum(0).astype(int).tolist(),'fn':((y==1)&(b==0)).sum(0).astype(int).tolist(),'support':y.sum(0).astype(int).tolist(),'score_contribution':contrib.tolist(),'contribution_sum':float(contrib.sum())}
def main():
 parts=json.loads(MANIFEST.read_text())['parts'];old_train=list(map(str,parts['train']['ids']));old_cal=list(map(str,parts['calibration']['ids']));old_screen=list(map(str,parts['screen']['ids']));known=old_train+old_cal+old_screen
 if [len(old_train),len(old_cal),len(old_screen)]!=[1553,500,1021] or len(set(known))!=3074:raise ValueError('small manifest partitions')
 folds=pd.read_csv(FOLDS,dtype={'item_id':str});
 if folds.item_id.duplicated().any() or len(folds)!=8964 or set(folds.fold)!={0,1,2}:raise ValueError('fold source')
 all_ids=pd.read_csv(LABELS,dtype={'item_id':str},usecols=['item_id']).item_id.astype(str).tolist()
 if len(all_ids)!=8964 or len(set(all_ids))!=8964 or set(all_ids)!=set(folds.item_id):raise ValueError('canonical ID lineage')
 old_payload={}; lineage={}
 for seed in (42,43):
  for depth in (4,12):
   a=load_npz(SMALL/f'depth{depth}_seed{seed}_predictions.npz');b=load_npz(EXT/f'depth{depth}_seed{seed}_predictions.npz')
   predicted_old_ids=old_cal+old_screen
   if a['item_id'].astype(str).tolist()!=predicted_old_ids or a['probability'].shape!=(1521,11) or a['prediction'].shape!=(1521,11):raise ValueError('small calibration_screen schema/order')
   if len(b['item_id'])!=5890 or set(b['item_id'].astype(str))&set(known) or b['probability'].shape!=(5890,11) or b['prediction'].shape!=(5890,11):raise ValueError('extended schema')
   ids=a['item_id'].astype(str).tolist()+b['item_id'].astype(str).tolist()
   if len(ids)!=7411 or len(set(ids))!=7411 or set(ids)!=set(all_ids)-set(old_train):raise ValueError('old prediction union coverage')
   old_payload[(seed,depth)]={x:np.concatenate([a[x],b[x]],0) for x in ('probability','prediction')};old_payload[(seed,depth)]['item_id']=np.asarray(ids,dtype='U36')
   lineage[f'old_depth{depth}_seed{seed}']={'small':str(SMALL/f'depth{depth}_seed{seed}_predictions.npz'),'extended':str(EXT/f'depth{depth}_seed{seed}_predictions.npz'),'small_sha256':sha(SMALL/f'depth{depth}_seed{seed}_predictions.npz'),'extended_sha256':sha(EXT/f'depth{depth}_seed{seed}_predictions.npz')}
 # Large is calibration500 followed by original fold0 held3003. Check it rather than assume it.
 large_payload={}; large_cal=None;held=None
 for seed in (42,43):
  for depth in (4,12):
   z=load_npz(LARGE/f'depth{depth}_seed{seed}_predictions.npz'); ids=z['item_id'].astype(str).tolist()
   if len(ids)!=3503 or len(set(ids))!=3503 or z['probability'].shape!=(3503,11) or z['prediction'].shape!=(3503,11):raise ValueError('large schema')
   if large_cal is None:large_cal,held=ids[:500],ids[500:]
   elif ids[:500]!=large_cal or ids[500:]!=held:raise ValueError('large arm IDs differ')
   large_payload[(seed,depth)]=z;lineage[f'large_depth{depth}_seed{seed}']={'path':str(LARGE/f'depth{depth}_seed{seed}_predictions.npz'),'sha256':sha(LARGE/f'depth{depth}_seed{seed}_predictions.npz')}
 if len(large_cal)!=500 or len(held)!=3003 or set(large_cal)&set(held) or set(held)!=set(folds.loc[folds.fold==0,'item_id']):raise ValueError('large fold0 held contract')
 large_train=[x for x in all_ids if x not in set(large_cal) and x not in set(held)]
 if len(large_train)!=5461 or set(large_train)&set(large_cal) or set(large_train)&set(held):raise ValueError('large train partition')
 if set(old_train)&set(held):raise ValueError('old train IDs lack predictions on large held')
 # Labels are first extracted only after every source/prediction lineage and partition gate succeeds.
 tab=pd.read_csv(LABELS,dtype={'item_id':str},usecols=['item_id',*TARGET_COLUMNS]).set_index('item_id');y=tab.loc[held,TARGET_COLUMNS].to_numpy()
 if y.shape!=(3003,11) or not np.isin(y,[0,1]).all():raise ValueError('held labels')
 y=y.astype(np.int8); records=[]
 for seed in (42,43):
  for depth in (4,12):
   old=old_payload[(seed,depth)];loc=pd.Index(old['item_id'].astype(str)).get_indexer(held)
   if (loc<0).any():raise ValueError('old held missing')
   om=metrics(y,old['probability'][loc],old['prediction'][loc]);nz=large_payload[(seed,depth)];nm=metrics(y,nz['probability'][500:],nz['prediction'][500:])
   dc=np.asarray(nm['score_contribution'])-np.asarray(om['score_contribution'])
   if not np.isclose(dc.sum(),nm['score']['score']-om['score']['score'],atol=1e-12):raise AssertionError('contribution sum')
   records.append({'seed':seed,'depth':depth,'old_train1553':om,'large_train5461':nm,'large_minus_old':{'score_delta':float(nm['score']['score']-om['score']['score']),'quality_f1_delta':float(nm['score']['quality_f1']-om['score']['quality_f1']),'artefacts_f1_delta':float(nm['score']['artefacts_f1']-om['score']['artefacts_f1']),'raw_ap_delta':(np.asarray(nm['raw_ap'])-np.asarray(om['raw_ap'])).tolist(),'label_f1_delta':(np.asarray(nm['label_f1'])-np.asarray(om['label_f1'])).tolist(),'score_contribution_delta':dc.tolist(),'score_contribution_delta_sum':float(dc.sum())}})
 output={'status':'completed_read_only','cohort':'same original fold0 held3003','target_columns':TARGET_COLUMNS,'partition_checks':{'old_train1553':len(old_train),'old_cal500':len(old_cal),'old_screen1021':len(old_screen),'old_prediction_union_calibration_screen_plus_extended':7411,'large_train5461':len(large_train),'large_cal500':len(large_cal),'large_held3003':len(held),'old_train_intersects_old_cal':len(set(old_train)&set(old_cal)),'large_train_intersects_large_cal':len(set(large_train)&set(large_cal)),'large_train_intersects_held':len(set(large_train)&set(held)),'old_cal_intersects_large_cal':len(set(old_cal)&set(large_cal)),'old_cal_intersects_held':len(set(old_cal)&set(held)),'old_train_intersects_held':len(set(old_train)&set(held))},'lineage':lineage,'inputs':{str(p):sha(p) for p in (MANIFEST,LABELS,FOLDS,SMALL/'config.json',EXT/'config.json',LARGE/'config.json')},'records':records,'limitations':['This is a same-held descriptive comparison of two full training regimes: train row count, optimizer-update count, calibration IDs and consequently learned preprocessing all differ. It does not identify a causal data-only effect.','Old predictions combine screen1021 and extended5890 artifacts by item_id. No raw probabilities, binaries, recipes, models or thresholds were modified or recomputed.','The original fold0 held labels and development artifacts have project history; this is not pristine external validation.']}
 out=LARGE/'data_scaling_analysis';out.mkdir(exist_ok=True);(out/'results.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
