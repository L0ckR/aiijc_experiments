"""Fixed held-out defect experts. Prediction gates finish before unseen labels are opened."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse,json,hashlib,sys
from pathlib import Path
import numpy as np,pandas as pd,torch
from sklearn.metrics import f1_score,average_precision_score
sys.path.insert(0,str(Path.cwd()))
from src.frozen_view_head import FrozenViewHead
from src.metrics import competition_score,enforce_quality_consistency
from src.config import TARGET_COLUMNS

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):Path(p).write_text(json.dumps(x,indent=2)+'\n')
def predict(model,v,g):
 model.eval()
 with torch.inference_mode():return np.concatenate([model(torch.from_numpy(v[i:i+64]),torch.from_numpy(g[i:i+64])).sigmoid().numpy() for i in range(0,len(v),64)])
def load_head(p,width):
 m=FrozenViewHead(2304,width);m.load_state_dict(torch.load(p,map_location='cpu',weights_only=False)['model'],strict=True);return m

def splice_columns(base,candidate,columns):
 result=base.copy();result[:,columns]=candidate[:,columns];other=[j for j in range(11) if j not in columns]
 if not np.array_equal(result[:,other],base[:,other]):raise AssertionError('Nonselectedproductioncolumns changed')
 return result

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--mode',choices=['predict','evaluate'],required=True);args=ap.parse_args();cfg=json.loads(Path(args.config).read_text());out=Path(cfg['output']);out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
 parent_gate=json.loads(Path(cfg['baseline_gate']).read_text());assert parent_gate['status']=='gate_passed'
 paths=[cfg['production_reference'],cfg['baseline_gate'],args.config,__file__,'src/frozen_view_head.py','src/metrics.py',cfg['geometry'],cfg['manifest'],cfg['folds'],cfg['experts_results'],cfg['image_cache']+'/train.npy',cfg['image_cache']+'/train_ids.csv',cfg['aux_cache']+'/semantic.npy',cfg['aux_cache']+'/text.npy',cfg['aux_cache']+'/ids.csv']+list(cfg['base_heads'].values())+list(cfg['base_predictions'].values())+list(cfg['text_heads'].values())+list(cfg['text_predictions'].values())
 hashes={p:sha(p) for p in paths}
 if args.mode=='predict':
  if (out/'predictions.npz').exists():raise FileExistsError('Freshpredictionsrequired')
  d=np.load(cfg['geometry']);ids=d['item_id'].astype(str);g=d['g'].astype(np.float32);assert g.shape==(8964,766) and len(set(ids))==8964
  manifest=json.loads(Path(cfg['manifest']).read_text());known=np.asarray(sum([manifest['parts'][p]['ids'] for p in ['train','calibration','screen']],[]));ix=pd.Index(ids).get_indexer(known);assert len(known)==3074 and ix.min()>=0
  folds=pd.read_csv(cfg['folds'],dtype={'item_id':str}).set_index('item_id');fold=folds.loc[ids,'fold'].to_numpy();new=~np.isin(ids,known);assert new.sum()==5890 and (fold==0).sum()==3003 and new[fold==0].all()
  ci=pd.read_csv(Path(cfg['image_cache'])/'train_ids.csv',dtype={'item_id':str}).item_id;vi=pd.Index(ci).get_indexer(ids);assert ci.is_unique and vi.min()>=0;v=np.asarray(np.load(Path(cfg['image_cache'])/'train.npy',mmap_mode='r')[vi],np.float32);assert v.shape==(8964,6,2304)
  pool=v[:,:,:1152].copy();pool/=np.maximum(np.linalg.norm(pool,axis=-1,keepdims=True),1e-12);text=np.load(Path(cfg['aux_cache'])/'text.npy');aux=np.einsum('nvd,kd->nvk',pool,text).astype(np.float32)
  ai=pd.read_csv(Path(cfg['aux_cache'])/'ids.csv',dtype={'item_id':str}).item_id;ax=pd.Index(ai).get_indexer(known);assert ai.is_unique and ax.min()>=0;oldaux=np.asarray(np.load(Path(cfg['aux_cache'])/'semantic.npy')[ax],np.float32);error=float(np.abs(aux[ix]-oldaux).max());assert error<=1e-6
  fit=oldaux[:1553].reshape(1553,264);mean=fit.mean(0,dtype=np.float64).astype(np.float32);std=np.maximum(fit.std(0,dtype=np.float64).astype(np.float32),1e-6);aug=np.concatenate([g,(aux.reshape(8964,264)-mean)/std],1).astype(np.float32)
  rows=json.loads(Path(cfg['experts_results']).read_text())['records'];saved={'item_id':ids,'fold':fold,'unseen_mask':new};gates={'semantic_max_abs':error,'known_rows':3074,'labels_read':False,'seed_gates':[]};definitions={'set':('OUTPUT:set',.25,'blend025_text'),'noisy':('OUTPUT:noisy',1.,'replace100_text'),'partial':('OUTPUT:partial',1.,'replace100_text')}
  for seed in cfg['seeds']:
   key=str(seed);bp=predict(load_head(cfg['base_heads'][key],766),v,g);tp=predict(load_head(cfg['text_heads'][key],1030),v,aug);bref=np.load(cfg['base_predictions'][key]);tref=np.load(cfg['text_predictions'][key]);be=float(np.abs(bp[ix]-bref['probabilities']).max());te=float(np.abs(tp[ix[1553:]]-tref['probabilities']).max());assert be<=1e-6 and te<=1e-6
   bb=enforce_quality_consistency(bp,float(bref['alpha']),str(bref['rule']))>=bref['thresholds'];refbb=enforce_quality_consistency(bref['probabilities'],float(bref['alpha']),str(bref['rule']))>=bref['thresholds'];assert np.array_equal(bb[ix],refbb)
   tb=enforce_quality_consistency(tp[ix[1553:]],float(tref['alpha']),str(tref['rule']))>=tref['thresholds'];reftext=enforce_quality_consistency(tref['probabilities'],float(tref['alpha']),str(tref['rule']))>=tref['thresholds'];assert np.array_equal(tb,reftext) and np.array_equal(tb[500:],tref['screen_binary'])
   gates['seed_gates'].append({'seed':seed,'baseline_probability_max_abs':be,'text_probability_max_abs':te,'baseline_binary_exact':True,'text_screen_binary_exact':True})
   saved[f'baseline_p_{seed}']=bp;saved[f'baseline_b_{seed}']=bb.astype(np.uint8);saved[f'text_p_{seed}']=tp;unionb=bb.copy();unionp=bp.copy()
   for name,(label,w,source) in definitions.items():
    j=TARGET_COLUMNS.index(label);record=next(r for r in rows if r['seed']==seed and r['arm']==source);threshold=float(record['thresholds'][j]);p=bp.copy();b=bb.copy();p[:,j]=(1-w)*bp[:,j]+w*tp[:,j];b[:,j]=p[:,j]>=threshold;unionp[:,j]=p[:,j];unionb[:,j]=b[:,j];assert np.array_equal(b[:,[k for k in range(11) if k!=j]],bb[:,[k for k in range(11) if k!=j]])
    saved[f'{name}_p_{seed}']=p;saved[f'{name}_b_{seed}']=b.astype(np.uint8)
   assert np.array_equal(unionb[:,-1],bb[:,-1]);saved[f'union_p_{seed}']=unionp;saved[f'union_b_{seed}']=unionb.astype(np.uint8)
  if hashes!={p:sha(p) for p in paths}:raise ValueError('Sourceschangedduringinference')
  np.savez_compressed(out/'predictions.npz',**saved);gates.update(source_sha256=hashes,predictions_sha256=sha(out/'predictions.npz'),complete=True);save(out/'prediction_gates.json',gates);print(json.dumps(gates['seed_gates']));return
 # Only this separate phase opens unseen target labels, after predictions and gates are committed.
 if (out/'results.json').exists():raise FileExistsError('Freshevaluationrequired')
 gates=json.loads((out/'prediction_gates.json').read_text());assert gates['complete'] and gates['source_sha256']==hashes and gates['predictions_sha256']==sha(out/'predictions.npz')
 a=np.load(out/'predictions.npz');ids=a['item_id'].astype(str);labels=pd.read_csv(cfg['labels'],dtype={'item_id':str}).set_index('item_id');y=labels.loc[ids,TARGET_COLUMNS].to_numpy(np.float32);assert np.isin(y,[0,1]).all();records=[]
 for group,mask in [('primary_fold0',a['fold']==0),('secondary_unseen5890',a['unseen_mask'])]:
  yy=y[mask];support=yy[:,:10].sum(0);total=support.sum()
  for seed in cfg['seeds']:
   base=a[f'baseline_b_{seed}'][mask];bm=competition_score(yy,base)
   for arm in ['baseline','set','noisy','partial','union']:
    b=a[f'{arm}_b_{seed}'][mask];p=a[f'{arm}_p_{seed}'][mask];assert np.array_equal(b[:,-1],base[:,-1]);m=competition_score(yy,b);per={}
    for j,label in enumerate(TARGET_COLUMNS):
     f=float(f1_score(yy[:,j],b[:,j],zero_division=0));bf=float(f1_score(yy[:,j],base[:,j],zero_division=0));per[label]={'f1':f,'baseline_f1':bf,'AP':float(average_precision_score(yy[:,j],p[:,j])),'contribution_delta':float(10*support[j]/total*(f-bf)) if j<10 else 0.}
    rng=np.random.default_rng(cfg['bootstrap_seed']+seed);draw=[]
    for _ in range(cfg['bootstrap_draws']):
     z=rng.integers(0,len(yy),len(yy));draw.append(competition_score(yy[z],b[z])['score']-competition_score(yy[z],base[z])['score'])
    records.append({'group':group,'rows':len(yy),'seed':seed,'arm':arm,'metrics':m,'delta':m['score']-bm['score'],'per_label':per,'quality_binary_exact':True,'paired_bootstrap95':np.quantile(draw,[.025,.975]).tolist()})
 # Secondary comparator: saved production fold0 decisions, same fixed expert bits.
 mask=a['fold']==0;foldids=ids[mask];yy=y[mask];prod=np.load(cfg['production_reference'],allow_pickle=False);prodids=prod['item_id'].astype(str)
 if len(prodids)!=3003 or len(set(prodids))!=3003 or set(prodids)!=set(foldids) or cfg['production_columns']!=TARGET_COLUMNS:raise ValueError('Productionfold0ID/column contract')
 position=pd.Index(prodids).get_indexer(foldids);base=np.asarray(prod['prediction'][position]);assert base.shape==(3003,11) and np.isin(base,[0,1]).all()
 bm=competition_score(yy,base)
 if abs(bm['score']-cfg['production_expected_score'])>1e-10:raise ValueError('Productionreference score replay failed')
 prod_records=[];prod_saved={'item_id':foldids,'baseline':base};label_sets={'set':['OUTPUT:set'],'noisy':['OUTPUT:noisy'],'partial':['OUTPUT:partial'],'union':['OUTPUT:set','OUTPUT:noisy','OUTPUT:partial']};support=yy[:,:10].sum(0)
 for seed in cfg['seeds']:
  for arm,names in label_sets.items():
   js=[TARGET_COLUMNS.index(n) for n in names];b=splice_columns(base,a[f'{arm}_b_{seed}'][mask],js);m=competition_score(yy,b);rng=np.random.default_rng(cfg['bootstrap_seed']+seed);draw=[]
   for _ in range(cfg['bootstrap_draws']):
    z=rng.integers(0,len(yy),len(yy));draw.append(competition_score(yy[z],b[z])['score']-competition_score(yy[z],base[z])['score'])
   per={}
   for j,label in enumerate(TARGET_COLUMNS):
    f=float(f1_score(yy[:,j],b[:,j],zero_division=0));bf=float(f1_score(yy[:,j],base[:,j],zero_division=0));per[label]={'f1':f,'baseline_f1':bf,'contribution_delta':float(10*support[j]/support.sum()*(f-bf)) if j<10 else 0.}
   prod_records.append({'group':'secondary_production_fold0','rows':3003,'seed':seed,'arm':arm,'selected_labels':names,'metrics':m,'baseline_metrics':bm,'delta':m['score']-bm['score'],'quality_binary_exact':True,'other_columns_exact':True,'per_label':per,'paired_bootstrap95':np.quantile(draw,[.025,.975]).tolist(),'AP_note':'Production comparator stores binaries only; AP is not inferred from binary predictions.'});prod_saved[f'{arm}_{seed}']=b
 np.savez_compressed(out/'production_splice_predictions.npz',**prod_saved)
 save(out/'results.json',{'complete':True,'records':records,'secondary_production_records':prod_records,'production_baseline_metrics':bm,
'predictions_before_labels':True,'prediction_sha256':gates['predictions_sha256'],'labels_sha256':sha(cfg['labels']),'source_sha256':hashes,'note':'Fixedposthocexpertsselectedonold1021screen;fold0unseenbytheseheads/selectionbutnotpristineinhistoricalproject. Secondary5890overlapsprimary;seedsarenotindependentdatasets. No refitting,recalibration orHPO.'})
if __name__=='__main__':main()
