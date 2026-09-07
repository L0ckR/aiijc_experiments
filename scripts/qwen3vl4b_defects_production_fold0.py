"""Fixed 10% Qwen3 defect splice into actual stat10 fold0; CPU evaluation only."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import average_precision_score,f1_score
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_image_candidate import calibration_splits
from src.config import TARGET_COLUMNS
from src.metrics import competition_score,optimize_thresholds
from scripts.production_text_softblend import bootstrap
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def csvprob(p,ids):
 d=pd.read_csv(p,dtype={'item_id':str}).set_index('item_id');cols=['p_'+x for x in TARGET_COLUMNS]
 if not d.index.is_unique or not set(ids).issubset(d.index) or not set(cols).issubset(d.columns):raise ValueError('source contract '+p)
 a=d.loc[ids,cols].to_numpy(float)
 if not np.isfinite(a).all() or a.min()<0 or a.max()>1:
  raise ValueError('probability range')
 return a
def expertprob(p,ids,probability_key):
 z=np.load(p,allow_pickle=True);key='item_id' if 'item_id' in z else 'ids';raw_ids=z[key]
 if raw_ids.ndim!=1 or not all(isinstance(v,str) for v in raw_ids.tolist()):
  raise ValueError('expert IDs must be plain strings')
 sid=raw_ids.astype(str);pr=z[probability_key];
 if len(sid)!=3003 or len(set(sid))!=3003 or pr.shape!=(3003,11) or not np.isfinite(pr).all() or pr.min()<0 or pr.max()>1:
  raise ValueError('expert artifact contract')
 ix=pd.Index(sid).get_indexer(ids)
 if (ix<0).any():
  raise ValueError('expert IDs')
 return pr[ix]
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);a=ap.parse_args();c=json.load(open(a.config));out=Path(c['output'])
 if (out/'results.json').exists():raise FileExistsError('fresh output required')
 lab=pd.read_csv(c['labels'],dtype={'item_id':str}).set_index('item_id');fold=pd.read_csv(c['folds'],dtype={'item_id':str}).set_index('item_id');ids=lab.index[fold.loc[lab.index,'fold']==0];y=lab.loc[ids,TARGET_COLUMNS].to_numpy(np.int8)
 src=[csvprob(p,ids) for p in c['production_raw_sources']];assert c['weight']==.10;prod=.45*src[0]+.45*src[1]+.10*src[2]
 refz=np.load(c['production_binary'],allow_pickle=False);ri=pd.Index(refz['item_id'].astype(str)).get_indexer(ids)
 if (ri<0).any() or len(set(refz['item_id'].astype(str)))!=len(refz['item_id']):raise ValueError('production binary IDs')
 reference=refz['prediction'][ri].astype(np.int8)
 labels=[TARGET_COLUMNS.index(x) for x in c['affected_labels']];splits=calibration_splits(y);base=reference.copy();production_thresholds=[]
 for part,(cal,held) in enumerate(splits):
  pt=optimize_thresholds(y[cal,:10],prod[cal,:10]);base[held,:10]=prod[held,:10]>=pt;production_thresholds.append({'part':part,'thresholds':pt.tolist()})
 if not np.array_equal(base,reference):raise ValueError('zero production replay failed')
 support=y[:,:10].sum(0);weights=np.r_[10*support/support.sum(),10];records=[];saved={'item_id':ids.to_numpy(str),'y':y,'production':reference};rawsave={'item_id':ids.to_numpy(str),'production_raw':prod};splitrows=[{'part':i,'fit_ids':ids[cal].tolist(),'held_ids':ids[held].tolist(),'production_defect_thresholds':production_thresholds[i]['thresholds']} for i,(cal,held) in enumerate(splits)];calibration=[]
 for seed,spec in c['expert_predictions'].items():
  expert=expertprob(spec['path'],ids,spec['key']);rawsave['expert_seed'+seed]=expert
  for arm,active in [('zero',[]),('abstract_only',[labels[0]]),('set_only',[labels[1]]),('joint',labels)]:
   raw=prod.copy()
   for j in active:raw[:,j]=(1-c['weight'])*prod[:,j]+c['weight']*expert[:,j]
   b=reference.copy()
   for part,(cal,held) in enumerate(splits):
    selected={}
    for j in active:
     threshold=float(optimize_thresholds(y[cal,j:j+1],raw[cal,j:j+1])[0]);b[held,j]=raw[held,j]>=threshold;selected[TARGET_COLUMNS[j]]=threshold
    calibration.append({'seed':int(seed),'arm':arm,'part':part,'affected_thresholds':selected})
   if arm=='zero' and not np.array_equal(b,reference):raise ValueError('zero arm changed')
   frozen=[j for j in range(11) if j not in active]
   if not np.array_equal(b[:,frozen],reference[:,frozen]):raise ValueError('nonselected changed')
   met=competition_score(y,b);f=f1_score(y,b,average=None,zero_division=0);per={TARGET_COLUMNS[j]:{'AP':float(average_precision_score(y[:,j],raw[:,j])) if j in active else None,'f1':float(f[j]),'support':int(y[:,j].sum()),'score_contribution':float(weights[j]*f[j])} for j in range(11)}
   key=arm+'_seed'+seed;saved[key]=b;rawsave[key]=raw;records.append({'seed':int(seed),'arm':arm,'active_labels':[TARGET_COLUMNS[j] for j in active],'metrics':met,'delta_vs_production':met['score']-competition_score(y,reference)['score'],'quality_exact':bool(np.array_equal(b[:,-1],reference[:,-1])),'nonselected_exact':True,'per_label':per})
 lookup={(x['seed'],x['arm']):x for x in records};contr=[]
 for seed in map(int,c['expert_predictions']):
  x=lookup[seed,'joint'];ci=bootstrap(y,saved['joint_seed'+str(seed)],reference,20260907,500);contr.append({'seed':seed,'joint_delta':x['delta_vs_production'],'conditional_bootstrap500_95':ci})
 paths=[a.config,__file__,c['labels'],c['folds'],c['production_binary'],*c['production_raw_sources'],*[x['path'] for x in c['expert_predictions'].values()],'src/metrics.py','scripts/evaluate_image_candidate.py'];hashes={p:sha(p) for p in paths}
 out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/'probabilities.npz',**rawsave);np.savez_compressed(out/'binaries.npz',**saved);(out/'split_ids.json').write_text(json.dumps(splitrows)+'\n');(out/'calibration.json').write_text(json.dumps(calibration)+'\n');(out/'results.json').write_text(json.dumps({'status':'completed','rows':3003,'production_metrics':competition_score(y,reference),'zero_replay_exact':True,'records':records,'primary_joint':contr,'source_sha256':hashes,'limitations':['Fold0 is reused development data, not pristine validation.','Fixed .10 splice; no weight/label/threshold grid and no test inference or LB claim.','Head seeds share feature extraction and evaluation rows.']},indent=2)+'\n')
if __name__=='__main__':main()
