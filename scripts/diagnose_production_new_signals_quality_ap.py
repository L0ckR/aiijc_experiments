"""Add direct/reconciled quality AP to an immutable production blend report."""
import argparse, hashlib, json, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
from scripts.evaluate_image_candidate import calibration_splits
from scripts.production_new_signals_blend_v2 import block_raw,load_csv
from src.config import TARGET_COLUMNS
from src.metrics import enforce_quality_consistency

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--report',required=True,type=Path);ap.add_argument('--output',required=True,type=Path);a=ap.parse_args()
 if a.output.exists():raise FileExistsError(a.output)
 c=json.loads((a.report/'config.json').read_text());res=json.loads((a.report/'results.json').read_text());lab=pd.read_csv(c['labels'],dtype={'item_id':str}).set_index('item_id');fold=pd.read_csv(c['folds'],dtype={'item_id':str}).set_index('item_id');ids=lab.index[fold.loc[lab.index,'fold'].to_numpy()==0];y=lab.loc[ids,TARGET_COLUMNS].to_numpy(np.int8);splits=calibration_splits(y)
 old=[load_csv(p,ids) for p in c['validation_sources']];qb=.5*old[0]+.5*old[1];db=.45*old[0][:,:10]+.45*old[1][:,:10]+.1*old[2][:,:10];z=np.load(c['signals'],allow_pickle=False);pos=pd.Index(z['item_id'].astype(str)).get_indexer(ids);surface=.5*z['surface_oof_42'][pos]+.5*z['surface_oof_43'][pos];paqa=z['paqa_oof'][pos];saved=np.load(a.report/'predictions.npz',allow_pickle=False);rows={};scores={}
 for rec in res['fixed_and_nested_records']:
  if rec['name'] in ('baseline','nested'):continue
  src=rec['source'];qe=surface if src=='surface' else paqa;de=surface
  if src=='mixed':qe=paqa
  if src=='zero':de=.5*z['zero_oof_42'][pos]+.5*z['zero_oof_43'][pos]
  q,d=block_raw(qb,db,qe,de,rec['qweight'],rec['dweight']);direct=q[:,10].copy();reconciled=np.empty(len(y));replay=saved[rec['name']].copy()
  for rr,(_,held) in zip(rec['recipes'],splits):
   recipe=rr['recipe'];adjusted=enforce_quality_consistency(q[held],recipe['quality_alpha'],recipe['quality_rule'])[:,-1];reconciled[held]=adjusted
   if not np.array_equal(adjusted>=recipe['quality_threshold'],replay[held,10]):raise AssertionError('quality binary replay changed')
  rows[rec['name']]={'direct_quality_ap':float(average_precision_score(y[:,-1],direct)),'reconciled_quality_ap':float(average_precision_score(y[:,-1],reconciled)),'saved_quality_binary_checked':True};scores[rec['name']+'_direct']=direct;scores[rec['name']+'_reconciled']=reconciled
 a.output.mkdir(parents=True);np.savez_compressed(a.output/'quality_scores.npz',item_id=ids.to_numpy(str),**scores);(a.output/'quality_ap_addendum.json').write_text(json.dumps({'status':'completed','rows':len(y),'arms':rows,'source_sha256':{'runner':sha(__file__),'config':sha(a.report/'config.json'),'results':sha(a.report/'results.json'),'predictions':sha(a.report/'predictions.npz')},'note':'Addendum only; no refit, threshold change, binary change, or score change.'},indent=2)+'\n')

if __name__=='__main__':main()
