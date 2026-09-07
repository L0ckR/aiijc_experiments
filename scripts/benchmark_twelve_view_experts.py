"""Posthoc fixed defect-only splices from the matched twelve-view DINO head."""
from __future__ import annotations
import argparse,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd
from sklearn.metrics import average_precision_score,f1_score
from src.config import TARGET_COLUMNS
from src.metrics import competition_score
from src.block_calibration import fit_block_calibration,apply_block_calibration

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def fast_score(y,b):
 y=np.asarray(y,dtype=np.float64);b=np.asarray(b,dtype=np.float64);tp=(y*b).sum(0);fp=((1-y)*b).sum(0);fn=(y*(1-b)).sum(0);f=2*tp/np.maximum(2*tp+fp+fn,1);w=y[:,:10].sum(0)
 return float(10*(f[-1]+(f[:10]*w).sum()/max(w.sum(),1)))
def bootstrap(y,a,b,seed):
 rng=np.random.default_rng(seed);d=np.empty(1000,np.float64)
 for k in range(1000):
  ix=rng.integers(0,len(y),len(y));d[k]=fast_score(y[ix],a[ix])-fast_score(y[ix],b[ix])
 return np.quantile(d,[.025,.975]).tolist()
def diagnostics(y,b,p):
 total=float(y[:,:10].sum());rows={}
 for j,name in enumerate(TARGET_COLUMNS):
  f=float(f1_score(y[:,j],b[:,j],zero_division=0));support=int(y[:,j].sum())
  rows[name]={'f1':f,'AP':float(average_precision_score(y[:,j],p[:,j])),'support':support,'score_contribution':float(10*f if j==10 else 10*f*support/total)}
 return rows
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True,type=Path);a=ap.parse_args();c=json.loads(a.config.read_text());out=Path(c['report'])
 if (out/'results.json').exists() or (out/'predictions.npz').exists():raise FileExistsError('fresh result required')
 pinned={str(k):str(v) for k,v in c['input_sha256'].items()}
 for p,h in pinned.items():
  if len(h)!=64 or sha(p)!=h:raise ValueError('source hash mismatch '+p)
 m=json.loads(Path(c['manifest']).read_text());parts=m['parts'];ids=np.asarray(sum((parts[x]['ids'] for x in ('train','calibration','screen')),[]),str)
 if [len(parts[x]['ids']) for x in ('train','calibration','screen')]!=[1553,500,1021] or len(set(ids))!=3074:raise ValueError('manifest contract')
 y=pd.read_csv(c['labels'],dtype={'item_id':str}).set_index('item_id').loc[ids,TARGET_COLUMNS].to_numpy(np.int8);cal=slice(1553,2053);screen=slice(2053,None)
 dz=np.load(c['dino_predictions'],allow_pickle=False)
 if dz['ids'].astype(str).tolist()!=ids[1553:].tolist() or not np.array_equal(dz['labels'],y[1553:]):raise ValueError('DINO prediction alignment/labels')
 labels={'abstract_only':[TARGET_COLUMNS.index('OUTPUT:abstract')],'noisy_only':[TARGET_COLUMNS.index('OUTPUT:noisy')],'abstract_noisy':[TARGET_COLUMNS.index('OUTPUT:abstract'),TARGET_COLUMNS.index('OUTPUT:noisy')]}
 records=[];saved={'item_id':ids[2053:],'y':y[screen]}
 for seed in c['seeds']:
  sz=np.load(c['siglip'][str(seed)],allow_pickle=False);sig=np.asarray(sz['probabilities'],np.float32);dino=np.asarray(dz[f'twelve_p_{seed}'],np.float32)
  if sig.shape!=(3074,11) or dino.shape!=(1521,11) or not np.isfinite(sig).all() or not np.isfinite(dino).all():raise ValueError('probability contract')
  base_recipe=fit_block_calibration(y[cal],sig[cal],sig[cal,:10]);base=apply_block_calibration(sig[screen],sig[screen,:10],base_recipe);bm=competition_score(y[screen],base)
  if abs(bm['score']-float(c['baseline_scores'][str(seed)]))>1e-12:raise AssertionError('selected SigLIP baseline mismatch')
  saved[f'baseline_seed{seed}']=base.astype(np.uint8);records.append({'seed':seed,'arm':'baseline','metrics':bm,'per_label':diagnostics(y[screen],base,sig[screen]),'calibration':base_recipe})
  for arm,chosen in labels.items():
   defect=sig[1553:,:10].copy()
   for j in chosen:defect[:,j]=.9*sig[1553:,j]+.1*dino[:,j]
   recipe=fit_block_calibration(y[cal],sig[cal],defect[:500]);b=apply_block_calibration(sig[screen],defect[500:],recipe)
   frozen=[j for j in range(10) if j not in chosen]
   if not np.array_equal(b[:,-1],base[:,-1]) or not np.array_equal(b[:,frozen],base[:,frozen]):raise AssertionError('frozen outputs changed')
   metric=competition_score(y[screen],b);raw=np.column_stack([defect[500:],sig[screen,-1]])
   rec={'seed':seed,'arm':arm,'selected_labels':[TARGET_COLUMNS[j] for j in chosen],'metrics':metric,'delta_vs_baseline':metric['score']-bm['score'],'conditional_bootstrap1000_95':bootstrap(y[screen],b,base,20260907+seed+len(chosen)*100),'per_label':diagnostics(y[screen],b,raw),'calibration':recipe,'quality_exact':True,'nonselected_defects_exact':True}
   records.append(rec);saved[f'{arm}_seed{seed}']=b.astype(np.uint8)
 out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/'predictions.npz',**saved)
 hashes={'runner':sha(__file__),'config':sha(a.config),**{p:sha(p) for p in pinned}}
 (out/'results.json').write_text(json.dumps({'status':'completed','rows':1021,'records':records,'source_sha256':hashes,'protocol':'Posthoc fixed .90 selected SigLIP + .10 DINO12 on abstract/noisy only; quality source is untouched SigLIP all11 with separate block calibration.','limitations':['Abstract/noisy were selected after inspecting this same screen; this is development evidence, not independent validation or promotion evidence.','Screen1021 has extensive prior reuse.']},indent=2)+'\n')
if __name__=='__main__':main()
