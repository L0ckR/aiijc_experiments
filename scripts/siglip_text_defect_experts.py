"""Fixed no-training defect-only blends; quality is frozen to selected SigLIP."""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, f1_score
sys.path.insert(0,str(Path.cwd()))
from src.config import TARGET_COLUMNS
from src.metrics import competition_score, enforce_quality_consistency, optimize_thresholds

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def qstats(y,p): return {'fp':int(((p==1)&(y==0)).sum()),'fn':int(((p==0)&(y==1)).sum()),'tp':int(((p==1)&(y==1)).sum()),'tn':int(((p==0)&(y==0)).sum())}
def metrics(y,b,p):
 m=competition_score(y,b); f={n:float(f1_score(y[:,j],b[:,j],zero_division=0)) for j,n in enumerate(TARGET_COLUMNS)}; ap={n:float(average_precision_score(y[:,j],p[:,j])) for j,n in enumerate(TARGET_COLUMNS)}
 return m,f,ap
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);a=ap.parse_args();c=json.loads(a.config.read_text());out=Path(c['output'])
 if (out/'results.json').exists():raise FileExistsError('fresh result required')
 m=json.loads(Path(c['manifest']).read_text());sizes=[len(m['parts'][x]['ids']) for x in ('train','calibration','screen')];ids=np.asarray(sum((m['parts'][x]['ids'] for x in ('train','calibration','screen')),[]),str)
 if sizes!=[1553,500,1021] or len(ids)!=3074 or len(set(ids))!=3074:raise ValueError('manifest')
 y=pd.read_csv(c['labels'],dtype={'item_id':str}).set_index('item_id').loc[ids,TARGET_COLUMNS].to_numpy(np.int8);cal=slice(1553,2053);screen=slice(2053,None);out.mkdir(parents=True,exist_ok=True)
 rows=[];saved={}; hashes={'config':sha(a.config),'runner':sha(__file__),'manifest':sha(c['manifest']),'labels':sha(c['labels'])}
 for seed in c['seeds']:
  base=np.load(c['baseline'][str(seed)],allow_pickle=False);bp=np.asarray(base['probabilities'],np.float32);bt=np.asarray(base['thresholds'],np.float32);ba,br=float(base['alpha']),str(base['rule'])
  if bp.shape!=(3074,11):raise ValueError('baseline shape')
  bb=enforce_quality_consistency(bp[screen],ba,br)>=bt
  base_m,base_f,base_ap=metrics(y[screen],bb,bp[screen]);expected=c['strong_scores'][str(seed)]
  if abs(base_m['score']-expected)>1e-10:raise AssertionError('strong baseline replay')
  text=np.load(c['text_semantic'][str(seed)],allow_pickle=False);zero=np.load(c['text_zero'][str(seed)],allow_pickle=False)
  for z,name in ((text,'text'),(zero,'zero')):
   if z['ids'].astype(str).tolist()!=ids[1553:].tolist() or not np.array_equal(z['labels'],y[1553:]):raise ValueError(f'{name} IDs/labels')
  sources={'strong_baseline':bp[1553:], 'replace100_text':np.asarray(text['probabilities'],np.float32), 'blend025_text':.75*bp[1553:]+.25*np.asarray(text['probabilities'],np.float32), 'replace100_zero_decomposition':np.asarray(zero['probabilities'],np.float32)}
  # C is chosen independently for each defect solely on calibration500, with ties preferring 0.
  cprob=np.empty((1521,11),np.float32); chosen=[]
  for j in range(10):
   choices=[]
   for w in c['per_label_weight_candidates']:
    p=(1-w)*bp[1553:,j]+w*np.asarray(text['probabilities'],np.float32)[:,j];t=optimize_thresholds(y[cal,j:j+1],p[:500,None])[0];f=float(f1_score(y[cal,j],p[:500]>=t,zero_division=0));choices.append((f,-w,w,t,p))
   _,_,w,t,p=max(choices,key=lambda q:(q[0],q[1]));cprob[:,j]=p;chosen.append({'label':TARGET_COLUMNS[j],'weight':w,'threshold':float(t),'calibration_f1':max(q[0] for q in choices)})
  cprob[:,-1]=bp[1553:,-1];sources['perlabel_cal_selected_text']=cprob
  hashes[f'baseline_{seed}']=sha(c['baseline'][str(seed)]);hashes[f'text_{seed}']=sha(c['text_semantic'][str(seed)]);hashes[f'zero_{seed}']=sha(c['text_zero'][str(seed)])
  for arm,p in sources.items():
   p=np.asarray(p,np.float32).copy();p[:,-1]=bp[1553:,-1]
   if arm=='strong_baseline': binary=bb.copy(); thresholds=bt.copy(); weights=None
   else:
    thresholds=np.empty(11,np.float32);thresholds[:10]=optimize_thresholds(y[cal,:10],p[:500,:10]);thresholds[-1]=bt[-1];binary=p[500:]>=thresholds
    binary[:,-1]=bb[:,-1];weights=chosen if arm=='perlabel_cal_selected_text' else None
   met,f,aps=metrics(y[screen],binary,p[500:]);
   if not np.array_equal(binary[:,-1],bb[:,-1]):raise AssertionError('quality changed')
   support=y[screen,:10].sum(0);total=support.sum();per={}
   for j,n in enumerate(TARGET_COLUMNS[:10]):per[n]={'support':int(support[j]),'baseline_f1':base_f[n],'f1':f[n],'f1_delta':f[n]-base_f[n],'baseline_ap':base_ap[n],'ap':aps[n],'ap_delta':aps[n]-base_ap[n],'weighted_defect_score_contribution_delta':float(10*support[j]/total*(f[n]-base_f[n]))}
   rng=np.random.default_rng(c['bootstrap_seed']+seed+list(sources).index(arm));d=[]
   for _ in range(c['bootstrap_draws']):
    ix=rng.integers(0,1021,1021);d.append(competition_score(y[screen][ix],binary[ix])['score']-competition_score(y[screen][ix],bb[ix])['score'])
   rows.append({'seed':seed,'arm':arm,'metrics':met,'score_delta_vs_strong':met['score']-base_m['score'],'quality_f1_delta_vs_strong':met['quality_f1']-base_m['quality_f1'],'weighted_defect_f1_delta_vs_strong':met['artefacts_f1']-base_m['artefacts_f1'],'quality_binary_exact_strong':True,'quality_confusion_exact_strong':qstats(y[screen,-1],binary[:,-1]),'per_label':per,'thresholds':thresholds.tolist(),'per_label_calibration_selection':weights,'paired_screen_bootstrap95':np.quantile(d,[.025,.975]).tolist()})
   saved[f'{arm}_probabilities_seed{seed}']=p;saved[f'{arm}_binary_seed{seed}']=binary.astype(np.uint8)
 np.savez_compressed(out/'predictions.npz',calibration_ids=ids[cal],screen_ids=ids[screen],calibration_y=y[cal],screen_y=y[screen],**saved)
 r={'status':'completed','rows':{'train':1553,'calibration':500,'screen':1021},'protocol':'No model training. Quality screen binary replays the matching selected SigLIP baseline exactly in every arm. Defect thresholds fit calibration500 only. Per-label C selects among weights[0,.25,1] jointly with its label threshold, ties prefer0; screen is frozen evaluation.','records':rows,'source_sha256':hashes,'note':'Conditional paired bootstrap; two seeds are fixed model instances, not independent datasets.'};(out/'results.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({'records':[{'seed':x['seed'],'arm':x['arm'],'delta':x['score_delta_vs_strong']} for x in rows]}))
if __name__=='__main__':main()
