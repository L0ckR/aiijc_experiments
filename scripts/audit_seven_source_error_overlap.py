"""Independent replay of the seven-source descriptive overlap artifact."""
import argparse, hashlib, json, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from src.block_calibration_v2 import apply_block_calibration_v2
from src.config import TARGET_COLUMNS
from src.metrics import competition_score
from src.nested_seven_contract import SOURCES, ids_sha256
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 a=argparse.ArgumentParser();a.add_argument('--config',type=Path,required=True);c=json.loads(a.parse_args().config.read_text());base=Path(c['primary']);r=json.loads((base/'results.json').read_text());z=np.load(base/'predictions.npz',allow_pickle=False);recipes=json.loads((base/'recipes.json').read_text());root=Path(c['nested']);plan=json.loads((root/'splits.json').read_text());ids=plan['item_ids'];loc={x:i for i,x in enumerate(ids)}
 labels=pd.read_csv(c['labels'],dtype={'item_id':str}).set_index('item_id').loc[ids,TARGET_COLUMNS].to_numpy('i1');stack=z['stack_binary'];checks={'ids':z['item_id'].astype(str).tolist()==ids,'labels':np.array_equal(labels,z['labels']),'pred_hash':sha(base/'predictions.npz')==r['predictions_sha256'],'recipe_hash':sha(base/'recipes.json')==r['recipes_sha256'],'sources':r['sources']==list(SOURCES),'baseline':competition_score(labels,stack)==r['baseline']}
 rec={(x['outer'],x['source']):x for x in recipes};votes=np.full((len(ids),11,7),-1,dtype='i1');lineage=[]
 for split in plan['outer_splits']:
  o=split['outer'];ix=np.asarray([loc[x] for x in split['held_ids']]);assert not set(split['dev_ids'])&set(split['cal_ids']) and not set(split['dev_ids'])&set(split['held_ids']) and not set(split['cal_ids'])&set(split['held_ids'])
  for si,s in enumerate(SOURCES):
   rr=rec[(o,s)];assert rr['cal_ids_sha256']==ids_sha256(split['cal_ids']) and rr['held_ids_sha256']==ids_sha256(split['held_ids'])
   votes[ix,:,si]=apply_block_calibration_v2(z['source_raw'][ix,:,si],z['source_raw'][ix,:10,si],rr['block_recipe'])
   p=root/f'fits/o{o}_dev_{s}';fr=json.loads((p/'fit_report.json').read_text());fit=fr.get('train_ids_sha256',fr.get('fit_id_sha256'));pred=fr.get('predict_ids_sha256',fr.get('predict_id_sha256'));ph=fr.get('predictions_sha256',fr.get('prediction_sha256'))
   lineage.append(fit==ids_sha256(split['dev_ids']) and pred==ids_sha256(split['cal_ids']+split['held_ids']) and ph==sha(p/'predictions.npz'))
 checks['votes']=np.array_equal(votes,z['block_v2_votes']);checks['lineage_21']=len(lineage)==21 and all(lineage)
 correct=(votes==labels[:,:,None]).sum(2);wrong=stack!=labels;hist=np.bincount(correct[wrong[:,-1],-1],minlength=8);repaired=np.where(wrong&(correct>0),labels,stack);q=r['variants']['block_v2']['per_label'][-1]
 checks['quality_counts']=int(wrong[:,-1].sum())==q['stack_errors']==801 and int(hist[0])==q['stack_errors_all_sources_wrong']==163 and int(hist[1:].sum())==q['stack_errors_at_least_one_source_correct']==638
 oracle=competition_score(labels,repaired);checks['oracle']=max(abs(oracle[k]-r['variants']['block_v2']['oracle_repair_metrics'][k]) for k in oracle)<1e-12
 out={'status':'pass' if all(checks.values()) else 'fail','checks':checks,'quality_histogram':hist.tolist(),'oracle_replay':oracle,'interpretation':'Oracle repair uses held truth and is a nondeployable upper-bound diagnostic, not a model score.','input_sha256':{str(base/'results.json'):sha(base/'results.json'),str(base/'predictions.npz'):sha(base/'predictions.npz'),str(base/'recipes.json'):sha(base/'recipes.json')}};op=Path(c['output']);op.mkdir(parents=True,exist_ok=True);(op/'results.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
