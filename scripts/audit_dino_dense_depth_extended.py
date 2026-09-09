"""Independent replay of frozen extended DINO predictions; no fitting."""
import argparse, hashlib, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, torch
from sklearn.metrics import average_precision_score, f1_score
from src.config import TARGET_COLUMNS
from src.metrics import competition_score

def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def score(y,b):return competition_score(y,b)
def splice(base,candidate,cols):
 out=base.copy();out[:,cols]=candidate[:,cols];return out
def main(cpath):
 c=json.loads(Path(cpath).read_text())
 for p,h in c['input_sha256'].items():
  if sha(p)!=h:raise ValueError('pin changed: '+p)
 source=json.loads(Path(c['source_config']).read_text()); model_config=json.loads(Path(source['model_config']).read_text())
 manifest=json.loads(Path(model_config['manifest']).read_text())
 known=[i for k in ('train','calibration','screen') for i in manifest['parts'][k]['ids']]
 full=pd.read_csv(c['labels'],dtype={'item_id':str}); assert full.item_id.is_unique and len(full)==8964
 ids=c['predict_ids'];assert len(ids)==5890 and len(set(ids))==5890 and not set(ids)&set(known) and set(ids)|set(known)==set(full.item_id)
 primary=json.loads(Path(c['primary_results']).read_text());complete=json.loads(Path(c['prediction_complete']).read_text())
 assert primary['status']=='completed' and primary['rows']==5890 and complete['status']=='completed' and len(complete['records'])==4
 entries={(x['seed'],x['depth']):x for x in source['models']};assert set(entries)=={(42,4),(42,12),(43,4),(43,12)}
 evidence={x['arm']:x for x in complete['records']}; arrays={}; metadata={}
 for key,entry in entries.items():
  seed,depth=key;arm=f'depth{depth}_seed{seed}';rec=evidence[arm]
  assert rec['seed']==seed and rec['depth']==depth and rec['replay_binary_exact'] is True and rec['replay_max_abs']<=1e-6
  assert sha(entry['checkpoint'])==entry['checkpoint_sha256'] and sha(entry['calibration'])==c['input_sha256'][entry['calibration']]
  ck=torch.load(entry['checkpoint'],map_location='cpu',weights_only=False)
  assert ck['seed']==seed and ck['depth']==depth and ck['training_ids']==manifest['parts']['train']['ids']
  pp=Path(c['prediction_dir'])/(arm+'_predictions.npz');assert sha(pp)==rec['predictions_sha256']
  with np.load(pp,allow_pickle=False) as z:
   assert z['item_id'].tolist()==ids and z['probability'].shape==(5890,11) and z['prediction'].shape==(5890,11)
   assert np.isfinite(z['probability']).all() and np.isin(z['prediction'],[0,1]).all()
   arrays[key]=(z['probability'].astype(np.float64),z['prediction'].astype(np.uint8))
  metadata[arm]={'checkpoint_seed':ck['seed'],'checkpoint_depth':ck['depth'],'training_ids':len(ck['training_ids']),
   'checkpoint_sha256':entry['checkpoint_sha256'],'calibration_sha256':c['input_sha256'][entry['calibration']],
   'producer_known16_replay_max_abs':rec['replay_max_abs'],'producer_known16_binary_exact':rec['replay_binary_exact']}
 y=full.set_index('item_id').loc[ids,TARGET_COLUMNS].to_numpy(np.uint8); records=[];saved={(x['seed'],x['arm']):x for x in primary['records']}
 rng=np.random.default_rng(c['bootstrap_seed'])
 for seed in (42,43):
  p4,b4=arrays[(seed,4)];p12,b12=arrays[(seed,12)]
  choices={'last4':(p4,b4),'all12':(p12,b12),'all10_defects_only':(splice(p4,p12,range(10)),splice(b4,b12,range(10))),
   'partial_scale_only':(splice(p4,p12,[6,7]),splice(b4,b12,[6,7]))}
  base=score(y,b4)
  for arm,(p,b) in choices.items():
   got=score(y,b);old=saved[(seed,arm)];assert all(abs(got[k]-old['score'][k])<1e-12 for k in got)
   ap=average_precision_score(y,p,average=None); f1=f1_score(y,b,average=None,zero_division=0)
   assert np.allclose(ap,old['raw_ap'],atol=1e-12,rtol=0) and np.allclose(f1,old['label_f1'],atol=1e-12,rtol=0)
   assert old['quality_binary_exact_vs_last4']==bool(np.array_equal(b[:,-1],b4[:,-1]))
   deltas=[]
   if arm!='last4':
    for _ in range(c['bootstrap_replicates']):
     ix=rng.integers(0,len(y),len(y));deltas.append(score(y[ix],b[ix])['score']-score(y[ix],b4[ix])['score'])
   records.append({'seed':seed,'arm':arm,'score':got,'delta_vs_last4':{k:got[k]-base[k] for k in got},'raw_ap':ap.tolist(),'label_f1':f1.tolist(),
    'quality_binary_exact_vs_last4':bool(np.array_equal(b[:,-1],b4[:,-1])),
    'paired_bootstrap_score_delta_ci95':None if not deltas else np.quantile(deltas,[.025,.975]).tolist()})
 out=Path(c['output']);out.mkdir(parents=True,exist_ok=False)
 result={'status':'PASS','rows':5890,'records':records,'checkpoint_metadata':metadata,'input_sha256':c['input_sha256'],
  'source_sha256':sha(__file__),'notes':['All metric values replayed from frozen predictions; no refit/recalibration/tuning.',
  'known16 values are audited evidence produced by the original GPU runner, not a new GPU replay.','Bootstrap is descriptive and conditional on reused label history.']}
 (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);a=ap.parse_args();main(a.config)
