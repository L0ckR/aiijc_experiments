"""Read-only independent checks for the fixed Qwen3 fold0 defect splice."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score
import pandas as pd
from scripts.evaluate_image_candidate import calibration_splits
from src.config import TARGET_COLUMNS
from src.metrics import competition_score,optimize_thresholds
from scripts.production_text_softblend import bootstrap

def main():
 p=argparse.ArgumentParser();p.add_argument('--report',type=Path,required=True);a=p.parse_args();d=a.report
 r=json.loads((d/'results.json').read_text()); c=json.loads((d/'config.json').read_text()); pr=np.load(d/'probabilities.npz',allow_pickle=True); b=np.load(d/'binaries.npz',allow_pickle=True); splits=json.loads((d/'split_ids.json').read_text()); cal=json.loads((d/'calibration.json').read_text())
 ids=np.asarray([str(x) for x in b['item_id']],dtype=str);y=b['y'];ref=b['production'];prod=pr['production_raw']; source_ids=np.asarray([str(x) for x in pr['item_id']],dtype=str); assert len(ids)==3003==len(set(ids)) and y.shape==(3003,11) and np.array_equal(ids,source_ids)
 lab=pd.read_csv(c['labels'],dtype={'item_id':str}).set_index('item_id');fold=pd.read_csv(c['folds'],dtype={'item_id':str}).set_index('item_id'); assert np.array_equal(ids,lab.index[fold.loc[lab.index,'fold']==0].to_numpy(str)) and np.array_equal(y,lab.loc[ids,TARGET_COLUMNS].to_numpy(np.int8))
 cols=['p_'+x for x in TARGET_COLUMNS]; rawsrc=[]
 for path in c['production_raw_sources']:
  x=pd.read_csv(path,dtype={'item_id':str}).set_index('item_id');rawsrc.append(x.loc[ids,cols].to_numpy(float))
 assert np.array_equal(prod,.45*rawsrc[0]+.45*rawsrc[1]+.10*rawsrc[2])
 assert competition_score(y,ref)==r['production_metrics']; assert all(np.array_equal(b['zero_seed'+s],ref) for s in ('42','43'))
 seen=[]
 for x in splits: seen+=x['held_ids']; assert set(x['fit_ids']).isdisjoint(x['held_ids'])
 assert sorted(seen)==sorted(ids.tolist())
 label_ix={x:TARGET_COLUMNS.index(x) for x in c['affected_labels']}; checks=[]
 for rec in r['records']:
  key=rec['arm']+'_seed'+str(rec['seed']); pred=b[key];raw=pr[key]; active=[label_ix[x] for x in rec['active_labels']]; frozen=[j for j in range(11) if j not in active]
  expert=pr['expert_seed'+str(rec['seed'])]; spec=c['expert_predictions'][str(rec['seed'])]; z=np.load(spec['path'],allow_pickle=True); zid=np.asarray([str(x) for x in z['item_id']],dtype=str); assert np.array_equal(expert,z[spec['key']][pd.Index(zid).get_indexer(ids)])
  for j in active: assert np.array_equal(raw[:,j],.9*prod[:,j]+.1*expert[:,j])
  assert np.array_equal(pred[:,frozen],ref[:,frozen]) and np.array_equal(pred[:,-1],ref[:,-1])
  assert abs(competition_score(y,pred)['score']-rec['metrics']['score'])<1e-12
  assert abs(rec['delta_vs_production']-(competition_score(y,pred)['score']-competition_score(y,ref)['score']))<1e-12
  f=f1_score(y,pred,average=None,zero_division=0); support=y[:,:10].sum(0); manual=10*f[-1]+10*np.dot(f[:10],support/support.sum()); assert abs(manual-rec['metrics']['score'])<1e-12
  for j,name in enumerate(TARGET_COLUMNS):
   got=rec['per_label'][name]; assert got['support']==int(y[:,j].sum()) and abs(got['f1']-f[j])<1e-12 and abs(got['score_contribution']-(10*f[j] if j==10 else 10*support[j]/support.sum()*f[j]))<1e-12
  for part,x in enumerate(splits):
   ix=np.isin(ids,x['held_ids']); fit=np.isin(ids,x['fit_ids'])
   for j in active:
    th=float(optimize_thresholds(y[fit,j:j+1],raw[fit,j:j+1])[0]); assert np.array_equal(pred[ix,j],raw[ix,j]>=th)
  checks.append(key)
 boot={str(s):bootstrap(y,b['joint_seed'+str(s)],ref,20260907,500) for s in (42,43)}
 for x in r['primary_joint']: assert np.allclose(boot[str(x['seed'])],x['conditional_bootstrap500_95'])
 hashes={str(p):hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in [a.report/'config.json',*c['production_raw_sources'],c['production_binary'],* [x['path'] for x in c['expert_predictions'].values()]]}; assert all(r['source_sha256'][p]==h for p,h in hashes.items())
 out={'status':'PASS','rows':3003,'checked_arms':checks,'quality_and_nonselected_exact':True,'split_held_partition_exact':True,'metric_replay':'independent sklearn F1 weighted defects + quality','bootstrap_joint500':boot,'source_hashes_checked':True}
 (d/'independent_audit.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
