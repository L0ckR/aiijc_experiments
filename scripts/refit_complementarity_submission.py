"""Materialize the corrected seven-source candidate after strict source contracts."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='4'
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np,pandas as pd,joblib
from sklearn.linear_model import LogisticRegression
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.config import TARGET_COLUMNS,SUBMISSION_COLUMNS
from src.metrics import enforce_quality_consistency
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def logits(p):
 p=np.clip(p,1e-5,1-1e-5);return np.log(p/(1-p))
def load(path,ids,columns):
 d=pd.read_csv(path,dtype={'item_id':str}).set_index('item_id')
 if not d.index.is_unique or set(d.index)!=set(ids) or d.columns.tolist()!=columns:raise ValueError('source contract '+path)
 a=d.loc[ids,columns].to_numpy(float)
 if not np.isfinite(a).all() or a.min()<0 or a.max()>1:raise ValueError('probability contract '+path)
 return a,d
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);a=ap.parse_args();cp=Path(a.config);c=json.loads(cp.read_text());out=Path(c['output']);models=Path(c['models'])
 if (out/'results.json').exists() or models.exists():raise FileExistsError('fresh output required')
 labels=pd.read_csv(c['labels'],dtype={'item_id':str}).set_index('item_id');ids=labels.index;testids=pd.read_csv(c['test_ids'],dtype={'item_id':str}).item_id.to_numpy(str);columns=['p_'+z for z in TARGET_COLUMNS]
 if not ids.is_unique or len(ids)!=8964 or len(testids)!=669 or len(set(testids))!=669:raise ValueError('label/test ID cardinality')
 if [x for x in labels.columns if x.startswith('OUTPUT:')]!=TARGET_COLUMNS:raise ValueError('label target order')
 oo=[];tt=[];audit={'train_rows':len(ids),'test_rows':len(testids),'target_order':TARGET_COLUMNS,'sources':{},'status':'passed_contracts'}
 for s in c['train_sources']:
  x,dx=load(s['path'],ids,columns);z,dz=load(s['test_path'],testids,columns);oo.append(x);tt.append(z)
  audit['sources'][s['name']]={'oof_path':s['path'],'test_path':s['test_path'],'oof_sha256':sha(s['path']),'test_sha256':sha(s['test_path']),'oof_rows':len(dx),'test_rows':len(dz),'target_columns_exact':True,'test_order_matches_data_test':bool(np.array_equal(dz.loc[testids].index.to_numpy(),testids)),'provenance':s['provenance'],'oof_mean':x.mean(0).tolist(),'test_mean':z.mean(0).tolist(),'test_minus_oof_mean':(z.mean(0)-x.mean(0)).tolist()}
 old=pd.read_csv(c['best_submission_comparator'],dtype={'item_id':str})
 expected=['item_id']+SUBMISSION_COLUMNS
 if old.columns.tolist()!=expected or old.item_id.tolist()!=testids.tolist() or not np.isin(old.iloc[:,1:].to_numpy(),[0,1]).all():raise ValueError('best comparator contract')
 audit['best_submission_comparator']={'path':c['best_submission_comparator'],'sha256':sha(c['best_submission_comparator']),'exact_669_test_order':True}
 (out/'source_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
 cross=json.load(open(c['crosscal_results']));recipes=[r['calibration'] for r in cross['per_partition'] if r['method']=='same_label_7source']
 if len(recipes)!=6:raise ValueError('six cross-calibration recipes required')
 thresholds=np.mean([r['thresholds'] for r in recipes],0);alpha=float(np.median([r['alpha'] for r in recipes]));rules=[r['rule'] for r in recipes]
 rc=c['calibration']
 if not np.allclose(thresholds,rc['thresholds']) or alpha!=rc['quality_alpha'] or rules.count('product')!=rules.count('max') or rc['quality_rule']!='product':raise ValueError('fixed calibration recipe mismatch')
 calibration={**rc,'recipes_used':len(recipes),'selected_rule_counts':{q:rules.count(q) for q in sorted(set(rules))},'validation':'mean thresholds and median alpha reconstructed from the six calibration-only partitions; product is the declared lexical tie-break'}
 x=np.stack(oo,2);xt=np.stack(tt,2);y=labels.loc[ids,TARGET_COLUMNS].to_numpy(np.int8);models.mkdir(parents=True);prob=np.empty((len(testids),11));model_rows=[]
 for j,target in enumerate(TARGET_COLUMNS):
  m=LogisticRegression(C=c['C'],max_iter=2000,random_state=c['fit_seed']);m.fit(logits(x[:,j,:]),y[:,j]);prob[:,j]=m.predict_proba(logits(xt[:,j,:]))[:,1]
  path=models/f'target_{j:02d}.joblib';joblib.dump(m,path);model_rows.append({'target':target,'path':str(path),'sha256':sha(path),'feature_order':[s['name'] for s in c['train_sources']],'coef':m.coef_.tolist(),'intercept':m.intercept_.tolist(),'n_iter':m.n_iter_.tolist()})
 binary=(enforce_quality_consistency(prob,alpha,rc['quality_rule'])>=thresholds).astype(np.int8)
 if binary.shape!=(669,11) or not np.isfinite(prob).all() or not np.isin(binary,[0,1]).all():raise ValueError('output contract')
 pd.DataFrame(prob,index=pd.Index(testids,name='item_id'),columns=columns).to_csv(out/'probabilities.csv')
 pd.DataFrame(binary,index=pd.Index(testids,name='item_id'),columns=SUBMISSION_COLUMNS).to_csv(out/'submission.csv')
 pd.DataFrame({'item_id':ids}).to_csv(out/'fit_ids.csv',index=False);pd.DataFrame({'item_id':testids}).to_csv(out/'test_ids.csv',index=False);(out/'calibration.json').write_text(json.dumps(calibration,indent=2)+'\n')
 changed=binary!=old.iloc[:,1:].to_numpy();files=[cp,Path(__file__),Path(c['crosscal_results']),Path(out/'source_audit.json'),Path(out/'calibration.json')]
 result={'status':'completed_candidate_for_review','train_rows':len(ids),'test_rows':len(testids),'model_count':11,'source_order':[s['name'] for s in c['train_sources']],'target_order':TARGET_COLUMNS,'calibration':calibration,'models':model_rows,'test_positive_counts':{t:int(binary[:,j].sum()) for j,t in enumerate(TARGET_COLUMNS)},'changed_cells_vs_best_stat10':int(changed.sum()),'changed_objects_vs_best_stat10':int(changed.any(1).sum()),'changed_cells_by_target_vs_best_stat10':{t:int(changed[:,j].sum()) for j,t in enumerate(TARGET_COLUMNS)},'independent_validation_score':None,'leaderboard_score':None,'auto_submitted':False,'source_sha256':{str(p):sha(p) for p in files},'submission_sha256':sha(out/'submission.csv'),'probabilities_sha256':sha(out/'probabilities.csv'),'limitation':'No test labels and no LB result. Component OOF-to-test model identities differ; fixed cross-calibration transfer is unvalidated. This export avoids the rejected three-source stack’s all-8964-label threshold optimization but cannot establish that its local gain transfers.'}
 (out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ['models','source_sha256','calibration']},indent=2))
if __name__=='__main__':main()
