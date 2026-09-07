"""Fixed PAQA quality-only transfer to reused original fold0."""
from __future__ import annotations
import argparse,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import joblib,numpy as np,pandas as pd
from sklearn.metrics import average_precision_score,f1_score
from src.config import TARGET_COLUMNS
from src.metrics import competition_score,enforce_quality_consistency
from src.block_calibration import apply_block_calibration

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def fast(y,b):
 y=np.asarray(y,np.float64);b=np.asarray(b,np.float64);tp=(y*b).sum(0);fp=((1-y)*b).sum(0);fn=(y*(1-b)).sum(0);f=2*tp/np.maximum(2*tp+fp+fn,1);w=y[:,:10].sum(0);return float(10*(f[-1]+(f[:10]*w).sum()/max(w.sum(),1)))
def boot(y,a,b,seed):
 rng=np.random.default_rng(seed);d=[]
 for _ in range(1000):
  ix=rng.integers(0,len(y),len(y));d.append(fast(y[ix],a[ix])-fast(y[ix],b[ix]))
 return np.quantile(d,[.025,.975]).tolist()
def predict(head,features):
 if not {'item_id','embedding','scores'}.issubset(features.files) or features['embedding'].ndim!=2 or features['embedding'].shape[1]!=512 or features['scores'].shape!=(len(features['embedding']),6):raise ValueError('PAQA feature schema')
 x=np.column_stack([features['embedding'],features['scores']]);
 if not np.isfinite(x).all():raise ValueError('nonfinite PAQA features')
 z=head['scaler'].transform(x);return np.column_stack([m.predict_proba(z)[:,1] for m in head['models']]).astype(np.float32)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True,type=Path);a=ap.parse_args();c=json.loads(a.config.read_text());out=Path(c['report'])
 if (out/'results.json').exists() or (out/'predictions.npz').exists():raise FileExistsError('fresh result required')
 pinned={str(k):str(v) for k,v in c['input_sha256'].items()}
 for p,h in pinned.items():
  if len(h)!=64 or sha(p)!=h:raise ValueError('source hash mismatch '+p)
 head=joblib.load(c['head'])
 if head.get('columns')!=TARGET_COLUMNS or head.get('feature_order')!='embedding512_then_scores6' or len(head.get('models',[]))!=11 or set(head.get('quality_blend_calibration',{}))!={'42','43'}:raise ValueError('frozen head contract')
 known=np.load(c['known_features'],allow_pickle=False);known_ref=np.load(c['known_probabilities'],allow_pickle=False);reference=np.load(c['known_reference_predictions'],allow_pickle=False)
 kp=predict(head,known)
 if known['item_id'].astype(str).tolist()!=known_ref['item_id'].astype(str).tolist() or np.max(np.abs(kp-known_ref['probabilities']))>float(c['known_atol']):raise AssertionError('known raw probability gate')
 manifest=json.loads(Path(c['manifest']).read_text());known_ids=np.asarray(sum((manifest['parts'][x]['ids'] for x in ('train','calibration','screen')),[]),str);screen_ids=known_ids[2053:]
 if known_ref['item_id'].astype(str).tolist()!=known_ids.tolist() or reference['item_id'].astype(str).tolist()!=screen_ids.tolist():raise ValueError('known ID gate')
 full=np.load(c['full_siglip'],allow_pickle=False);all_ids=full['item_id'].astype(str)
 if len(all_ids)!=8964 or len(np.unique(all_ids))!=len(all_ids) or full['fold'].shape!=(len(all_ids),):raise ValueError('full SigLIP ID/fold contract')
 known_pos=pd.Index(all_ids).get_indexer(known_ids)
 if (known_pos<0).any():raise ValueError('known IDs absent from full SigLIP cache')
 selected={}
 siglip_known_max_abs={}
 for seed in c['seeds']:
  sel=np.load(c['known_siglip'][str(seed)],allow_pickle=False);selected[seed]=sel
  sig=np.asarray(sel['probabilities'])
  pdiff=float(np.max(np.abs(np.asarray(full[f'baseline_p_{seed}'])[known_pos].astype(np.float64)-sig.astype(np.float64))));siglip_known_max_abs[str(seed)]=pdiff
  if pdiff>float(c['known_siglip_atol']):raise AssertionError('full/selected SigLIP probability mismatch')
  original_b=(enforce_quality_consistency(sig[2053:],float(sel['alpha']),str(sel['rule']))>=np.asarray(sel['thresholds'])).astype(np.uint8)
  if not np.array_equal(original_b,reference[f'baseline_seed{seed}']):raise AssertionError('original selected calibration/screen mismatch')
  if not np.array_equal(np.asarray(full[f'baseline_b_{seed}'])[known_pos[2053:]],reference[f'baseline_seed{seed}']):raise AssertionError('full SigLIP screen binary mismatch')
  mix=.9*sig+.1*kp;recipe=head['quality_blend_calibration'][str(seed)]['calibration'];b=apply_block_calibration(mix[2053:],sig[2053:,:10],recipe)
  if not head['quality_blend_calibration'][str(seed)]['binary_exact'] or not np.array_equal(b,reference[f'sig90_paqa518_lr10_quality_only_seed{seed}_binary']):raise AssertionError('known binary/calibration gate')
 # No fold0 labels are loaded before all known-screen gates above pass.
 fold=np.load(c['fold0_features'],allow_pickle=False);fp=predict(head,fold);ids=fold['item_id'].astype(str)
 if len(ids)!=3003 or len(np.unique(ids))!=len(ids):raise ValueError('fold0 feature ID contract')
 pos=pd.Index(all_ids).get_indexer(ids)
 if (pos<0).any() or not np.all(np.asarray(full['fold'])[pos]==0) or set(ids)!=set(all_ids[np.asarray(full['fold'])==0]):raise ValueError('fold0 feature/production ID alignment')
 labels=pd.read_csv(c['labels'],dtype={'item_id':str}).set_index('item_id').loc[ids,TARGET_COLUMNS].to_numpy(np.int8);records=[];saved={'item_id':ids,'y':labels,'paqa_probability':fp}
 for seed in c['seeds']:
  sig=np.asarray(full[f'baseline_p_{seed}'][pos],np.float32);base=np.asarray(full[f'baseline_b_{seed}'][pos],np.uint8);sel=selected[seed]
  reconstructed=(enforce_quality_consistency(sig,float(sel['alpha']),str(sel['rule']))>=np.asarray(sel['thresholds'])).astype(np.uint8)
  if not np.array_equal(reconstructed,base):raise AssertionError('fold0 full binary differs from original selected calibration')
  mix=.9*sig+.1*fp;recipe=head['quality_blend_calibration'][str(seed)]['calibration'];cand=apply_block_calibration(mix,sig[:,:10],recipe)
  if not np.array_equal(cand[:,:10],base[:,:10]):raise AssertionError('defect block changed')
  bm=competition_score(labels,base);cm=competition_score(labels,cand);truth=labels[:,-1];bp=base[:,-1];cp=cand[:,-1]
  records.append({'seed':seed,'baseline_metrics':bm,'candidate_metrics':cm,'delta':cm['score']-bm['score'],'quality_f1_delta':cm['quality_f1']-bm['quality_f1'],'quality_ap_baseline':float(average_precision_score(truth,sig[:,-1])),'quality_ap_candidate':float(average_precision_score(truth,mix[:,-1])),'quality_confusion_baseline':{'tp':int(((truth==1)&(bp==1)).sum()),'fp':int(((truth==0)&(bp==1)).sum()),'fn':int(((truth==1)&(bp==0)).sum())},'quality_confusion_candidate':{'tp':int(((truth==1)&(cp==1)).sum()),'fp':int(((truth==0)&(cp==1)).sum()),'fn':int(((truth==1)&(cp==0)).sum())},'conditional_bootstrap1000_95':boot(labels,cand,base,20260907+seed),'defects_exact':True,'calibration':recipe})
  saved[f'baseline_seed{seed}']=base;saved[f'candidate_seed{seed}']=cand.astype(np.uint8);saved[f'mixed_probability_seed{seed}']=mix
 out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/'predictions.npz',**saved);(out/'results.json').write_text(json.dumps({'status':'completed','rows':3003,'known_gate':{'paqa_raw_max_abs':float(np.max(np.abs(kp-known_ref['probabilities']))),'paqa_binary_exact_both_seeds':True,'full_siglip_known_probability_max_abs':siglip_known_max_abs,'full_siglip_screen_binaries_exact':True,'fold0_original_calibration_replay_exact':True},'records':records,'source_sha256':{'runner':sha(__file__),'config':sha(a.config),**{p:sha(p) for p in pinned}},'limitations':['Original fold0 is reused development data, not independent validation.','Baseline is the frozen selected SigLIP head, not the stat10 production ensemble.']},indent=2)+'\n')
if __name__=='__main__':main()
