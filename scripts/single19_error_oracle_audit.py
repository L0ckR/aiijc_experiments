"""CPU-only descriptive OOF error overlap and threshold ceilings, no predictor fitting."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys,json,hashlib,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd
from sklearn.metrics import average_precision_score,f1_score
from src.config import TARGET_COLUMNS
from src.metrics import competition_score,optimize_quality_blend,enforce_quality_consistency
from scripts.evaluate_image_candidate import calibration_splits,load_predictions
SOURCES={0:{'siglip_metric':'models_siglip2_metric_finetune_v1/oof_image_fold_0.csv','siglip_pool':'reports/single19_pool_fold0_matched_independent/pool/oof_image_fold_0.csv','convnext_large':'models_research/convnext_large_fold0/oof_image_fold_0.csv','dinov2_allblocks':'models_dinov2_allblocks/oof_image_fold_0.csv','clip_shaded12':'models_clip_shaded12_finetune/oof_image_fold_0.csv','siglip_frozen':'models_siglip2_so400m_bce/oof_image_fold_0.csv','dgcnn':'models_dgcnn_finetune_gate/oof_fold_0.csv','topology_tabular':'models_topology_logloss/oof_geometry.csv'},1:{'siglip_pool':'reports/single19_pool_fold1_independent/oof_image_fold_1.csv','siglip_pool_only':'reports/single19_pool_only_fold1_independent/oof_image_fold_1.csv','siglip_metric':'reports/single19_metric_fold1_final/oof_image_fold_1.csv','siglip_bce':'reports/single19_bce_fold1_final/oof_image_fold_1.csv','siglip_last1':'reports/single19_last1_fold1_independent/oof_image_fold_1.csv'}}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def best_f1(y,p):
 order=np.argsort(-p,kind='stable');s=p[order];tp=np.cumsum(y[order]);ends=np.flatnonzero(np.r_[s[:-1]!=s[1:],True]);f=2*tp/(np.arange(len(y))+1+y.sum());return float(max(0,np.max(f[ends])))
def main():
 start=time.monotonic();out=Path('reports/single19_error_oracle_audit');out.mkdir(exist_ok=False)
 labels=pd.read_csv('data/AIC_data/train.csv').set_index('item_id');folds=pd.read_csv('models/folds.csv').set_index('item_id');report={'note':'Descriptive reused OOF only. Same-row threshold ceilings and truth-aware oracle choices are NOT deployable models or generalization estimates. No probabilities are blended or model trained. Representation/label-noise ceilings cannot be identified from these finite predictions. Epoch budgets differ for some sources; this is error diversity, not causal training comparison.','folds':{},'source_hashes':{}}
 for fold,sources in SOURCES.items():
  ids=labels.index[folds.loc[labels.index,'fold']==fold];y=labels.loc[ids,TARGET_COLUMNS].to_numpy(int);weights=np.r_[y[:,:-1].sum(0)/y[:,:-1].sum(),1.]*10;splits=calibration_splits(y);models={};preds={};probs={}
  for name,path in sources.items():
   frame=pd.read_csv(path);assert frame.item_id.is_unique
   assert set(frame.item_id)==set(ids) or (name=='topology_tabular' and set(frame.item_id)==set(labels.index))
   p=load_predictions(path,ids);pred=np.zeros_like(y,dtype=bool);rules=[]
   for tr,ev in splits:
    a,r,t,_=optimize_quality_blend(y[tr],p[tr]);pred[ev]=enforce_quality_consistency(p[ev],a,r)>=t;rules.append({'alpha':a,'rule':r,'thresholds':t.tolist()})
   metrics=competition_score(y,pred);f1=f1_score(y,pred,average=None,zero_division=0);ap=average_precision_score(y,p,average=None);raw=np.array([best_f1(y[:,j],p[:,j]) for j in range(11)])
   corrected=max(best_f1(y[:,-1],enforce_quality_consistency(p,float(a),r)[:,-1]) for r in ['product','max'] for a in np.linspace(0,1,21));ceiling=raw.copy();ceiling[-1]=corrected
   models[name]={'path':path,'cross_calibrated':metrics,'f1':f1.tolist(),'ap':ap.tolist(),'raw_threshold_oracle_f1':raw.tolist(),'quality_consistency_threshold_oracle_f1':corrected,'threshold_oracle_score':float(weights@ceiling),'calibration_recoverable_optimistic':float(weights@ceiling-metrics['score']),'gap_to_19':19-metrics['score'],'remaining_to_19_after_oracle_threshold':float(19-weights@ceiling),'loss_to_perfect_by_label':(weights*(1-f1)).tolist(),'remaining_to_perfect_after_oracle_by_label':(weights*(1-ceiling)).tolist(),'calibration_rules':rules};preds[name]=pred;probs[name]=p;report['source_hashes'][path]=sha(path);print('MODEL',fold,name,metrics['score'],float(weights@ceiling),flush=True)
  names=list(models);base=names[0];b=preds[base];pairs={}
  for name in names[1:]:
   p=preds[name];wrong=b!=y;other=p!=y;rescue=wrong&~other;harm=~wrong&other;joint=wrong&other;oracle=np.where(rescue,y,b)
   pairs[name]={'rescued_base_errors':rescue.sum(0).tolist(),'new_errors':harm.sum(0).tolist(),'both_wrong':joint.sum(0).tolist(),'error_jaccard':(joint.sum(0)/np.maximum(1,(wrong|other).sum(0))).tolist(),'base_errors_rescued_fraction':(rescue.sum(0)/np.maximum(1,wrong.sum(0))).tolist(),'truth_aware_pair_oracle_score':competition_score(y,oracle)['score'],'truth_aware_pair_oracle_gain':competition_score(y,oracle)['score']-models[base]['cross_calibrated']['score']}
  stack=np.stack([preds[n] for n in names]);allwrong=np.all(stack!=y,axis=0);oracle=np.where(allwrong,1-y,y)
  maxf=np.max(np.array([m['raw_threshold_oracle_f1'][:-1]+[m['quality_consistency_threshold_oracle_f1']] for m in models.values()]),axis=0)
  report['folds'][str(fold)]={'rows':len(ids),'ids_sha256':hashlib.sha256('\n'.join(ids).encode()).hexdigest(),'base':base,'labels':TARGET_COLUMNS,'support':y.sum(0).tolist(),'score_weight':weights.tolist(),'models':models,'pairs_vs_base':pairs,'all_models_wrong_by_label':allwrong.sum(0).tolist(),'truth_aware_all_model_oracle':competition_score(y,oracle),'best_model_per_label_plus_threshold_oracle_score':float(weights@maxf),'best_model_per_label_plus_threshold_oracle_f1':maxf.tolist()}
  np.savez_compressed(out/f'fold{fold}_cross_calibrated.npz',ids=ids.to_numpy(str),y=y,names=np.array(names),predictions=stack)
 report['elapsed_seconds']=time.monotonic()-start;report['gpu']=False;report['training']=False;(out/'audit.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
