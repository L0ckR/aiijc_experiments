"""Read-only error-profile comparison of old1553 and large5461 DINO models on same held3003."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from src.config import TARGET_COLUMNS

def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def load(p):
 with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def validate(cfg,path):
 if cfg['config_path']!=str(path) or cfg['pairs']!=['depth4_seed42','depth4_seed43','depth12_seed42','depth12_seed43'] or set(cfg['pairs_paths'])!=set(cfg['pairs']):raise ValueError('fixed pair plan')
 if set(cfg['input_sha256'])!=set(cfg['input_paths']):raise ValueError('input pin set')
 for p,h in cfg['input_sha256'].items():
  if sha(p)!=h:raise ValueError('input changed '+p)
def summary(y,old_b,new_b):
 defects=y[:,:10]; q=y[:,-1].astype(bool); n=defects.sum(1)
 # Quality FP: predicted good although at least one true defect; strata are prespecified cardinality.
 qfp=(~q)&(new_b[:,-1].astype(bool)); old_qfp=(~q)&(old_b[:,-1].astype(bool))
 rows=[]
 for name,mask in [('single_true_defect',n==1),('multiple_true_defects',n>=2)]:
  den=int(mask.sum()); rows.append({'stratum':name,'support':den,'old_quality_fp':int((old_qfp&mask).sum()),'large_quality_fp':int((qfp&mask).sum()),'old_quality_fp_rate':float((old_qfp&mask).sum()/den) if den else None,'large_quality_fp_rate':float((qfp&mask).sum()/den) if den else None})
 good=q; old_fn=good&(~old_b[:,-1].astype(bool)); new_fn=good&(~new_b[:,-1].astype(bool))
 transition={'good_support':int(good.sum()),'both_correct':int((good&old_b[:,-1].astype(bool)&new_b[:,-1].astype(bool)).sum()),'rescued_good_fn':int((old_fn&(~new_fn)).sum()),'lost_good_fn':int(((~old_fn)&new_fn).sum()),'both_good_fn':int((old_fn&new_fn).sum())}
 # Exact profile tables are descriptive only: every observed profile is retained, with normalized denominators.
 profile=np.array([''.join(map(str,row.tolist())) for row in defects],dtype='U10'); table=[]
 for token in np.unique(profile):
  mask=profile==token; den=int(mask.sum());table.append({'defect_profile_bits':token,'support':den,'defect_count':int(defects[mask][0].sum()),'old_quality_fp':int((old_qfp&mask).sum()),'large_quality_fp':int((qfp&mask).sum()),'old_quality_fp_rate':float((old_qfp&mask).sum()/den),'large_quality_fp_rate':float((qfp&mask).sum()/den)})
 return {'quality_fp_by_cardinality':rows,'good_quality_fn_transition':transition,'exact_true_defect_profiles':sorted(table,key=lambda x:(-x['support'],x['defect_profile_bits']))}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);args=ap.parse_args();cfg=json.loads(args.config.read_text());validate(cfg,args.config)
 outdir=Path(cfg['output'])
 if outdir.exists():raise FileExistsError('fresh output required')
 m=json.loads(Path(cfg['manifest']).read_text())['parts'];cal=list(map(str,m['calibration']['ids']));screen=list(map(str,m['screen']['ids']));old_ids=cal+screen
 # Load and validate all eight unchanged prediction sources and the paired held ID cohort before labels.
 loaded={}; held=None
 for pair,paths in cfg['pairs_paths'].items():
  oldsmall,oldextended,large=[load(paths[k]) for k in ('old_small','old_extended','large')]
  if oldsmall['item_id'].astype(str).tolist()!=old_ids or oldsmall['prediction'].shape!=(1521,11) or not np.isfinite(oldsmall['prediction']).all() or not np.isin(oldsmall['prediction'],[0,1]).all():raise ValueError('old small order/binary')
  combo_ids=oldsmall['item_id'].astype(str).tolist()+oldextended['item_id'].astype(str).tolist()
  if len(combo_ids)!=7411 or len(set(combo_ids))!=7411 or oldextended['prediction'].shape!=(5890,11) or not np.isfinite(oldextended['prediction']).all() or not np.isin(oldextended['prediction'],[0,1]).all():raise ValueError('old union/binary')
  ids=large['item_id'].astype(str).tolist()
  if len(ids)!=3503 or len(set(ids))!=3503 or ids[:500]!=cal or large['prediction'].shape!=(3503,11) or not np.isfinite(large['prediction']).all() or not np.isin(large['prediction'],[0,1]).all():raise ValueError('large schema/calibration/binary')
  if held is None:held=ids[500:]
  if ids[500:]!=held:raise ValueError('paired held IDs differ')
  loc=pd.Index(combo_ids).get_indexer(held)
  if (loc<0).any():raise ValueError('old lacks held')
  loaded[pair]={'old':np.concatenate([oldsmall['prediction'],oldextended['prediction']],0)[loc].astype(np.int8),'large':large['prediction'][500:].astype(np.int8)}
 # Only after all source and cohort gates have passed, read held labels.
 labels=pd.read_csv(cfg['labels'],dtype={'item_id':str},usecols=['item_id',*TARGET_COLUMNS]).set_index('item_id')
 if labels.index.duplicated().any() or set(held)-set(labels.index):raise ValueError('label coverage')
 y=labels.loc[held,TARGET_COLUMNS].to_numpy()
 if y.shape!=(3003,11) or not np.isin(y,[0,1]).all():raise ValueError('label schema')
 out={'status':'completed_read_only','cohort':'same original fold0 held3003','pairs':{},'held_ids_sha256':hashlib.sha256(json.dumps(held,separators=(',',':'),ensure_ascii=False).encode()).hexdigest(),'inputs':cfg['input_sha256'],'limitations':['Descriptive reused-development comparison; no causal sample-size claim.','All four prespecified depth/seed pairs are reported; profile rates are normalized by support and are not used for selection.','No raw probabilities, training, inference, calibration, thresholds, or bootstrap were performed.']}
 for pair,v in loaded.items():out['pairs'][pair]=summary(y,v['old'],v['large'])
 outdir.mkdir(parents=True)
 dump(outdir/'results.json',out)
if __name__=='__main__':main()
