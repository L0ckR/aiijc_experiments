import hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import f1_score
ROOT=Path(__file__).resolve().parents[5];RUN=ROOT/'experiments/ensembles/reports/20260910_quality_expert_stack7_fixed_r01'
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def metric(y,b):
 q=float(f1_score(y[:,-1],b[:,-1],zero_division=0));d=float(f1_score(y[:,:10],b[:,:10],average='weighted',zero_division=0));return {'quality_f1':q,'defects_f1':d,'score':10*(q+d)}
def confusion(y,b):return {n:int(((y==t)&(b==p)).sum()) for n,t,p in [('tp',1,1),('fp',0,1),('fn',1,0),('tn',0,0)]}
cfg=json.loads((RUN/'config.json').read_text());primary=json.loads((RUN/'output/results.json').read_text())
for p,h in cfg['input_sha256'].items():assert sha(ROOT/p)==h,p
with np.load(RUN/'output/fixed_splices.npz',allow_pickle=False) as z:f={k:z[k].copy() for k in z.files}
with np.load(ROOT/cfg['stack'],allow_pickle=False) as z:s={k:z[k].copy() for k in ('item_id','labels','outer_fold','stack_binary')}
ids=f['item_id'].astype(str);sid=s['item_id'].astype(str);ix=pd.Index(sid).get_indexer(ids);assert len(ids)==len(set(ids))==5890 and (ix>=0).all()
parts=json.loads((ROOT/cfg['manifest']).read_text())['parts'];known=sum((parts[k]['ids'] for k in ('train','calibration','screen')),[]);assert set(ids)==set(sid)-set(known)
labels=pd.read_csv(ROOT/cfg['labels'],dtype={'item_id':str}).set_index('item_id');cols=['OUTPUT:abstract','OUTPUT:artifacts','OUTPUT:intersection','OUTPUT:lowpoly','OUTPUT:noisy','OUTPUT:open','OUTPUT:partial','OUTPUT:scale','OUTPUT:set','OUTPUT:simple','OUTPUT:quality'];yall=labels.loc[sid,cols].to_numpy('i1');assert np.array_equal(yall,s['labels'])
assert metric(yall,s['stack_binary'])==primary['full_stack_replay'];y=yall[ix];base=s['stack_binary'][ix];assert metric(y,base)==primary['baseline'];assert np.array_equal(base,f['stack_binary']) and np.array_equal(s['outer_fold'][ix],f['outer_fold'])
rows=[]
for row in primary['records']:
 b=f[f"{row['arm']}_seed{row['seed']}"];assert np.array_equal(b[:,:10],base[:,:10]);m=metric(y,b);c=confusion(y[:,-1],b[:,-1]);assert m==row['metrics'] and c==row['quality'];assert abs(row['delta_score']-(m['score']-primary['baseline']['score']))<1e-12
 rows.append({'seed':row['seed'],'arm':row['arm'],'metrics':m,'delta_score':row['delta_score'],'quality':c,'defects10_exact':True,'bootstrap_ci95':row['bootstrap']['ci95']})
out={'status':'passed','rows':5890,'canonical_ids_labels_exact':True,'full_stack_replay_exact':True,'all6_scores_confusions_exact':True,'all6_defects10_exact':True,'baseline_quality':confusion(y[:,-1],base[:,-1]),'records':rows,'results_sha256':sha(RUN/'output/results.json'),'splices_sha256':sha(RUN/'output/fixed_splices.npz'),'limitations':'Fixed saved endpoints on reused labels; no fitting, selection, or LB claim.'}
(RUN/'independent_audit/results.json').write_text(json.dumps(out,indent=2)+'\n')
