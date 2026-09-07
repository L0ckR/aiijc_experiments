import sys;sys.path.insert(0,'.')
import json,numpy as np,pandas as pd
from pathlib import Path
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from catboost import CatBoostClassifier
from src.config import TARGET_COLUMNS
from src.tabular_pipeline import assemble,cleaned_geometry
x,_,_=assemble(Path('data/AIC_data'),'train');x=cleaned_geometry(x).replace([np.inf,-np.inf],np.nan);y=pd.read_csv('data/AIC_data/train.csv',dtype={'item_id':str}).set_index('item_id').loc[x.index,TARGET_COLUMNS].to_numpy();fold=pd.read_csv('experiments/baseline_and_other/models/models/folds.csv',dtype={'item_id':str}).set_index('item_id').loc[x.index,'fold'].to_numpy();cols=[c for c in x if c.startswith(('tri_','local_','render_'))];p=np.zeros((len(x),10));q=np.zeros(len(x));rec=[]
for o in range(3):
 tr=np.flatnonzero(fold!=o);he=np.flatnonzero(fold==o);fit,cal=train_test_split(tr,train_size=.75,random_state=42,stratify=y[tr,-1]);imp=SimpleImputer(strategy='median').fit(x.iloc[fit][cols]);a=imp.transform(x.iloc[fit][cols]);b=imp.transform(x.iloc[he][cols]);cc=imp.transform(x.iloc[cal][cols]);pc=np.zeros((len(cal),10));
 for j in range(10):
  m=CatBoostClassifier(depth=3,iterations=150,learning_rate=.03,l2_leaf_reg=10,thread_count=2,verbose=False,random_seed=42);m.fit(a,y[fit,j]);p[he,j]=m.predict_proba(b)[:,1];pc[:,j]=m.predict_proba(cc)[:,1]
 meta=LogisticRegression(C=.1,max_iter=1000).fit(pc,y[cal,-1]);qc=meta.predict_proba(pc)[:,1];ths=np.unique(qc);th=max(ths,key=lambda t:f1_score(y[cal,-1],qc>=t));q[he]=meta.predict_proba(p[he])[:,1];rec.append({'fold':o,'threshold':float(th),'quality_f1':f1_score(y[he,-1],q[he]>=th)})
r=Path('experiments/tabular/reports/20260907_quality_from_defect_experts_r03');
global_threshold=float(np.median([z['threshold'] for z in rec]));
json.dump({'rows':len(x),'features':len(cols),'folds':rec,'oof_quality_f1':f1_score(y[:,-1],q>=global_threshold),'global_threshold':global_threshold,'predicted_positive_rate':float((q>=global_threshold).mean()),'true_positive_rate':float(y[:,-1].mean()),'note':'Experts are fit on outer-fit only; meta quality model is fit on calibration expert probabilities. Threshold is selected on calibration only per outer fold. Exploratory, no submission.'},open(r/'results.json','w'),indent=2);np.savez_compressed(r/'predictions.npz',item_id=x.index.to_numpy(str),expert=p,quality=q,y=y)
