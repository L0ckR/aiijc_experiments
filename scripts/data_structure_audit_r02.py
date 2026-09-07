import sys;sys.path.insert(0,".")
import json, numpy as np,pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedKFold,cross_val_predict
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score,f1_score
from src.tabular_pipeline import assemble,cleaned_geometry
from src.config import TARGET_COLUMNS
root=Path('data/AIC_data');tr,_,_=assemble(root,'train');te,_,_=assemble(root,'test');tr=cleaned_geometry(tr);te=cleaned_geometry(te)
common=[c for c in tr if c in te and pd.api.types.is_numeric_dtype(tr[c])];x=pd.concat([tr[common],te[common]]).replace([np.inf,-np.inf],np.nan);dom=np.r_[np.zeros(len(tr)),np.ones(len(te))]
# bounded domain OOF; impute median explicitly
m=make_pipeline(SimpleImputer(strategy='median',add_indicator=True),HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=15,l2_regularization=5,random_state=42))
p=cross_val_predict(m,x,dom,cv=StratifiedKFold(3,shuffle=True,random_state=42),method='predict_proba',n_jobs=2)[:,1];auc=roc_auc_score(dom,p)
q=[]
for c in common:
 a=tr[c].replace([np.inf,-np.inf],np.nan);b=te[c].replace([np.inf,-np.inf],np.nan);q.append((c,float(a.isna().mean()),float(b.isna().mean()),float(a.median()),float(b.median()),float(b.median()-a.median())))
q=sorted(q,key=lambda z:abs(z[-1]),reverse=True)[:20]
lab=pd.read_csv(root/'train.csv',dtype={'item_id':str}).set_index('item_id');y=lab[TARGET_COLUMNS].to_numpy();card=y[:,:10].sum(1);co=y[:,:10].astype(np.int64).T@y[:,:10].astype(np.int64);prev=y[:,:10].mean(0);lift=(co/len(y))/np.maximum.outer(prev,prev)
# baseline quality error by cardinality from saved held predictions
z=np.load('experiments/ensembles/reports/20260907_quality_two_stage_fold0_r02/raw_held_probabilities.npz'); zid=z['item_id'].astype(str); assert len(zid)==len(set(zid)); ly=lab.loc[zid,TARGET_COLUMNS].to_numpy(); assert np.array_equal(ly,z['y']); c=ly[:,:10].sum(1); q=ly[:,-1]; assert np.all(q[c>0]==0) and np.all(q[c==0]==1); pp=z['fixed_stat10'][:,-1]; groups={str(k):({'rows':int((c==k).sum()),'quality_recall':float((pp[c==k]==1).mean())} if k==0 else {'rows':int((c==k).sum()),'quality_false_positive_rate':float((pp[c==k]==1).mean())}) for k in np.unique(c)}
d={'raw_feature_domain_classifier_oof_auc':float(auc),'raw_feature_count':len(common),'top_raw_median_shifts':q,'label_cardinality_counts':pd.Series(card).value_counts().sort_index().to_dict(),'top_cooccurrence_lift':[{'a':TARGET_COLUMNS[i],'b':TARGET_COLUMNS[j],'lift':float(lift[i,j])} for i,j in np.dstack(np.unravel_index(np.argsort(np.triu(lift,1).ravel())[-10:],lift.shape))[0]],'quality_f1_by_defect_cardinality_fold0_saved':groups,'caveat':'Raw-feature domain AUC is descriptive covariate shift, no test labels. Quality grouping uses saved fold0 predictions only; exploratory.'}
json.dump(d,open('experiments/ensembles/reports/20260907_data_structure_audit_r02/results.json','w'),indent=2,default=lambda x:x.tolist() if hasattr(x,'tolist') else x.item())
