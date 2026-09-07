import sys;sys.path.insert(0,'.')
import json,numpy as np,pandas as pd
from pathlib import Path
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from catboost import CatBoostClassifier
from src.config import TARGET_COLUMNS
from src.tabular_pipeline import assemble,cleaned_geometry
x,_,_=assemble(Path('data/AIC_data'),'train');x=cleaned_geometry(x).replace([np.inf,-np.inf],np.nan);y=pd.read_csv('data/AIC_data/train.csv',dtype={'item_id':str}).set_index('item_id').loc[x.index,TARGET_COLUMNS].to_numpy();fold=pd.read_csv('experiments/baseline_and_other/models/models/folds.csv',dtype={'item_id':str}).set_index('item_id').loc[x.index,'fold'].to_numpy();cols=[c for c in x if c.startswith(('tri_','local_','render_'))];p=np.zeros((len(x),10));q=np.zeros(len(x));rec=[]
for o in range(3):
 tr=np.flatnonzero(fold!=o);he=np.flatnonzero(fold==o);imp=SimpleImputer(strategy='median').fit(x.iloc[tr][cols]);a=imp.transform(x.iloc[tr][cols]);b=imp.transform(x.iloc[he][cols]);
 for j in range(10):
  m=CatBoostClassifier(depth=3,iterations=150,learning_rate=.03,l2_leaf_reg=10,thread_count=2,verbose=False,random_seed=42);m.fit(a,y[tr,j]);p[he,j]=m.predict_proba(b)[:,1]
 meta=LogisticRegression(C=.1,max_iter=1000).fit(p[tr],y[tr,-1]);q[he]=meta.predict_proba(p[he])[:,1];rec.append({'fold':o,'quality_f1':f1_score(y[he,-1],q[he]>=.5)})
r=Path('experiments/tabular/reports/20260907_quality_from_defect_experts_r01');json.dump({'rows':len(x),'features':len(cols),'folds':rec,'oof_quality_f1':f1_score(y[:,-1],q>=.5),'note':'Meta head used expert probabilities but experts are not nested within meta train; exploratory.'},open(r/'results.json','w'),indent=2);np.savez_compressed(r/'predictions.npz',item_id=x.index.to_numpy(str),expert=p,quality=q,y=y)
