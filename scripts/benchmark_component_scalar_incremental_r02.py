"""Versioned label-staged ten-component CatBoost increment over exact raw-v2."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import sys, time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score
from scripts.benchmark_canonical_stat_screen import load_cache, paired_frames, targets, sha
from scripts.stat_tail_moment_ablation_r03 import transform
from src.tabular_pipeline import assemble, cleaned_geometry
from src.config import TARGET_COLUMNS
from src.block_calibration_v2 import fit_block_calibration_v2, apply_block_calibration_v2
from src.metrics import competition_score, enforce_quality_consistency

COMPONENT_COLUMNS = ['real_group_count','overflow_present','largest_group_area_fraction','overflow_area_fraction','invisible_group_count','invisible_group_fraction','best_view_occupancy_min','best_view_occupancy_median','best_view_occupancy_max','thinness_min_size_over_max_size']
AVAILABILITY_COLUMN = 'component_object_available'


def component_block(summary, ids, train_ids):
    if summary.index.duplicated().any() or set(ids) != set(summary.index) or len(summary) != len(ids): raise ValueError('component summary IDs')
    values=summary.loc[ids, COMPONENT_COLUMNS].copy()
    availability=(~values.isna().all(axis=1)).astype(float)
    values[AVAILABILITY_COLUMN]=availability
    train=values.loc[train_ids].replace([np.inf,-np.inf],np.nan)
    medians=train.median().fillna(0.)
    constant=[col for col in values if train[col].fillna(medians[col]).nunique(dropna=False)<=1]
    kept=[col for col in values if col not in constant]
    filled=values.loc[:,kept].replace([np.inf,-np.inf],np.nan).fillna(medians[kept])
    if not np.isfinite(filled.to_numpy()).all(): raise ValueError('component imputation')
    return filled, {'all_columns':COMPONENT_COLUMNS+[AVAILABILITY_COLUMN],'kept_columns':kept,'dropped_constant_train1553':constant,'medians_train1553':medians.to_dict()}


def defect_only_splice(control_binary, candidate_binary):
    control_binary=np.asarray(control_binary);candidate_binary=np.asarray(candidate_binary)
    if control_binary.shape!=candidate_binary.shape or control_binary.ndim!=2 or control_binary.shape[1]!=11:raise ValueError('splice shapes')
    result=control_binary.copy();result[:,:10]=candidate_binary[:,:10]
    if not np.array_equal(result[:,-1],control_binary[:,-1]):raise AssertionError('quality changed in defect-only splice')
    return result


def main():
 p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);args=p.parse_args();cfg=json.loads(args.config.read_text())
 if cfg['seeds']!=[42,43] or cfg['model']!={'loss_function':'MultiLogloss','iterations':300,'depth':6,'learning_rate':.05,'l2_leaf_reg':10,'thread_count':4,'verbose':False,'allow_writing_files':False}:raise ValueError('fixed two-fit recipe')
 required={cfg[k] for k in ['manifest','labels','raw_v2','base_predictions','base_results','component_summary']};required.update(['scripts/benchmark_component_scalar_incremental_r02.py','tests/test_component_scalar_incremental_r02.py','scripts/benchmark_canonical_stat_screen.py','scripts/stat_tail_moment_ablation_r03.py','src/tabular_pipeline.py','src/config.py','src/block_calibration_v2.py','src/metrics.py',str(Path(cfg['base_models'])/'raw_v2_preprocessing.json'),*[str(Path(cfg['base_models'])/f'raw_v2_seed{seed}.cbm') for seed in cfg['seeds']],*[str(Path(cfg['data_root'])/f'train_{name}.csv') for name in ['features','topology','stat_v1']]])
 if not required.issubset(cfg['input_sha256']):raise ValueError('missing pins')
 for path,h in cfg['input_sha256'].items():
  if sha(path)!=h:raise ValueError('pin changed: '+path)
 out,models=Path(cfg['output']),Path(cfg['models'])
 if out.exists() or models.exists():raise FileExistsError('fresh output/models required')
 manifest=json.loads(Path(cfg['manifest']).read_text())['parts'];ids={k:manifest[k]['ids'] for k in ['train','calibration','screen']};all_ids=sum(ids.values(),[])
 if [len(ids[k]) for k in ids]!=[1553,500,1021] or len(set(all_ids))!=3074:raise ValueError('manifest split')
 # Stage 1: only training labels may be read before candidate probabilities are frozen.
 label_columns=['item_id']+TARGET_COLUMNS
 train_frame=pd.read_csv(cfg['labels'],dtype={'item_id':str},usecols=label_columns).set_index('item_id')
 if train_frame.index.duplicated().any():raise ValueError('duplicate canonical label IDs')
 ytrain=targets(train_frame.loc[ids['train']])
 names,raw=load_cache(cfg['raw_v2'],all_ids,'stat_global_area_v2');base=cleaned_geometry(assemble(Path(cfg['data_root']),'train')[0]).loc[all_ids];frames,_=paired_frames(base,names,raw,raw)
 prep=json.loads((Path(cfg['base_models'])/'raw_v2_preprocessing.json').read_text())
 xbase={k:transform(frames['raw_v2'].loc[ids[k]],prep) for k in ids}
 with np.load(cfg['base_predictions'],allow_pickle=False) as stored:
  base_npz={key: stored[key].copy() for key in stored.files}
 base_result=json.loads(Path(cfg['base_results']).read_text())
 raw_records=[row for row in base_result.get('records',[]) if row.get('arm')=='raw_v2']
 if base_result.get('status')!='completed' or len(raw_records)!=2 or {row.get('seed') for row in raw_records}!={42,43}:
  raise ValueError('base raw-v2 result provenance')
 for seed in cfg['seeds']:
  row=next(row for row in raw_records if row['seed']==seed)
  model_path=Path(cfg['base_models'])/f'raw_v2_seed{seed}.cbm'
  if row.get('model_sha256')!=sha(model_path) or row.get('preprocessing_sha256')!=sha(Path(cfg['base_models'])/'raw_v2_preprocessing.json'):
   raise ValueError('base raw-v2 model/preprocessing lineage')
 for k in ['train_ids','cal_ids','screen_ids']:
  expected=np.asarray(ids[{'train_ids':'train','cal_ids':'calibration','screen_ids':'screen'}[k]])
  if not np.array_equal(base_npz[k],expected):raise ValueError('base ID lineage')
 # Exact old raw control model replay before candidate fitting.
 control={}
 for seed in cfg['seeds']:
  model=CatBoostClassifier();model.load_model(Path(cfg['base_models'])/f'raw_v2_seed{seed}.cbm')
  for part,key in [('calibration','p_cal'),('screen','p_screen')]:
   replay=np.asarray(model.predict_proba(xbase[part]));saved=base_npz[f'raw_v2_seed{seed}_{key}']
   if not np.array_equal(replay,saved):raise AssertionError('raw control replay '+str(seed)+part)
  recipe=next(row for row in raw_records if row['seed']==seed)['calibration']
  replay_b=apply_block_calibration_v2(base_npz[f'raw_v2_seed{seed}_p_screen'], base_npz[f'raw_v2_seed{seed}_p_screen'][:,:10], recipe).astype('u1')
  if not np.array_equal(replay_b,base_npz[f'raw_v2_seed{seed}_b_screen']):raise AssertionError('raw control binary replay '+str(seed))
  control[seed]={'p_cal':base_npz[f'raw_v2_seed{seed}_p_cal'].copy(),'p_screen':base_npz[f'raw_v2_seed{seed}_p_screen'].copy(),'b_screen':base_npz[f'raw_v2_seed{seed}_b_screen'].copy(),'calibration':recipe}
 summary=pd.read_csv(cfg['component_summary'],dtype={'item_id':str}).set_index('item_id');block,block_prep=component_block(summary,all_ids,ids['train'])
 x={k:np.concatenate([xbase[k],block.loc[ids[k]].to_numpy(np.float64)],axis=1) for k in ids}
 out.mkdir(parents=True);models.mkdir(parents=True);(models/'component_preprocessing.json').write_text(json.dumps(block_prep,indent=2)+'\n')
 saved={};records=[];fitted={};started=time.monotonic()
 # Stage 2: fit both fixed seeds and persist every raw cal/screen tensor before calibration labels are read.
 for seed in cfg['seeds']:
  m=CatBoostClassifier(**cfg['model'],random_seed=seed);m.fit(x['train'],ytrain);mp=models/f'candidate_seed{seed}.cbm';m.save_model(mp)
  pcal,ps=np.asarray(m.predict_proba(x['calibration'])),np.asarray(m.predict_proba(x['screen']));restore=CatBoostClassifier();restore.load_model(mp)
  if not np.array_equal(pcal,restore.predict_proba(x['calibration'])) or not np.array_equal(ps,restore.predict_proba(x['screen'])):raise AssertionError('candidate serialized cal/screen replay')
  fitted[seed]={'pcal':pcal,'ps':ps,'model_path':mp,'model_sha256':sha(mp)}
  saved.update({f'candidate_seed{seed}_p_cal':pcal,f'candidate_seed{seed}_p_screen':ps,
                f'control_seed{seed}_p_cal':control[seed]['p_cal'],f'control_seed{seed}_p_screen':control[seed]['p_screen'],f'control_seed{seed}_b_screen':control[seed]['b_screen']})
 np.savez_compressed(out/'raw_outputs_before_calibration_labels.npz',cal_ids=np.asarray(ids['calibration']),screen_ids=np.asarray(ids['screen']),**saved)
 # Stage 3: calibration labels enter only after every model's raw outputs are immutable.
 cal_frame=pd.read_csv(cfg['labels'],dtype={'item_id':str},usecols=label_columns).set_index('item_id');ycal=targets(cal_frame.loc[ids['calibration']])
 if not np.array_equal(base_npz['cal_labels'],ycal):raise ValueError('archived baseline calibration labels mismatch canonical labels')
 for seed in cfg['seeds']:
  pcal,ps=fitted[seed]['pcal'],fitted[seed]['ps'];recipe=fit_block_calibration_v2(ycal,pcal,pcal[:,:10]);b=apply_block_calibration_v2(ps,ps[:,:10],recipe)
  defect_only=defect_only_splice(control[seed]['b_screen'],b)
  fitted[seed].update({'recipe':recipe,'b':b,'defect_only':defect_only})
  saved.update({f'candidate_seed{seed}_b_screen':b.astype('u1'),f'candidate_seed{seed}_defect_only_b_screen':defect_only.astype('u1')})
 np.savez_compressed(out/'frozen_binaries_before_screen_labels.npz',screen_ids=np.asarray(ids['screen']),**{k:v for k,v in saved.items() if k.endswith('_b_screen')})
 # Stage 4: screen labels are read only after both recipes and all final binaries are frozen.
 screen_frame=pd.read_csv(cfg['labels'],dtype={'item_id':str},usecols=label_columns).set_index('item_id');yscreen=targets(screen_frame.loc[ids['screen']])
 if not np.array_equal(base_npz['screen_labels'],yscreen):raise ValueError('archived baseline screen labels mismatch canonical labels')
 for seed in cfg['seeds']:
  ps=fitted[seed]['ps'];recipe=fitted[seed]['recipe'];b=fitted[seed]['b'];defect_only=fitted[seed]['defect_only']
  qraw=ps[:,-1];qrecon=enforce_quality_consistency(ps.astype('f8'),recipe['quality']['alpha'],recipe['quality']['rule'])[:,-1]
  records.append({'seed':seed,'model_path':str(fitted[seed]['model_path']),'model_sha256':fitted[seed]['model_sha256'],'calibration':recipe,'full_metrics':competition_score(yscreen,b),'defect_only_quality_control_metrics':competition_score(yscreen,defect_only),'quality_ap_raw':float(average_precision_score(yscreen[:,-1],qraw)),'quality_ap_reconciled':float(average_precision_score(yscreen[:,-1],qrecon)),'candidate_vs_control_defect_binary_changed':int((b[:,:10]!=control[seed]['b_screen'][:,:10]).sum())})
 np.savez_compressed(out/'predictions.npz',train_ids=np.asarray(ids['train']),cal_ids=np.asarray(ids['calibration']),screen_ids=np.asarray(ids['screen']),cal_labels=ycal,screen_labels=yscreen,**saved)
 result={'status':'completed','fits':2,'records':records,'component_preprocessing':block_prep,'control_replay':'all 1521 saved raw-v2 cal/screen probabilities and screen binaries exactly replayed before candidate fit','label_staging':'train labels for fit; all raw outputs frozen before cal labels; all recipes/binaries frozen before screen labels','config_sha256':sha(args.config),'input_sha256':cfg['input_sha256'],'predictions_sha256':sha(out/'predictions.npz'),'raw_outputs_sha256':sha(out/'raw_outputs_before_calibration_labels.npz'),'frozen_binaries_sha256':sha(out/'frozen_binaries_before_screen_labels.npz'),'seconds':time.monotonic()-started,'limitations':['Fixed all-ten component scalars plus availability only; no subset choice or HPO.','Development screen reuse; no production/export decision.','Defect-only arm freezes each seed’s saved raw-v2 quality binary.']}
 (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
