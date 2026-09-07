import sys;sys.path.insert(0,'.')
import json,numpy as np,pandas as pd
from pathlib import Path
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from src.config import TARGET_COLUMNS

def block(d):
 v=lambda n:np.column_stack([d[f'render_view{i}_{n}'] for i in range(6)])
 occ=v('occupancy');cx=v('center_x');cy=v('center_y');comp=v('components');largest=v('largest')
 # new derived inter-view discrepancies: centroid variance/range, occupancy margin/range and fragmentation disagreement.
 return np.c_[cx.std(1),cy.std(1),cx.max(1)-cx.min(1),cy.max(1)-cy.min(1),np.minimum.reduce([occ,1-occ]).min(1),occ.max(1)-occ.min(1),comp.max(1)-comp.min(1),comp.std(1),largest.max(1)-largest.min(1),np.abs(comp-largest).mean(1)]
def main():
 out=Path('experiments/tabular/reports/20260907_render_view_anomaly_partialscale_r01');d=pd.read_csv('data/AIC_data/train_stat_v1.csv',dtype={'item_id':str}).set_index('item_id');lab=pd.read_csv('data/AIC_data/train.csv',dtype={'item_id':str}).set_index('item_id').loc[d.index];fo=pd.read_csv('experiments/baseline_and_other/models/models/folds.csv',dtype={'item_id':str}).set_index('item_id').loc[d.index,'fold'].to_numpy();x=block(d);y=lab[['OUTPUT:partial','OUTPUT:scale']].to_numpy();res=[]
 for mode,z in [('control',np.zeros_like(x)),('anomaly',x)]:
  pred=np.zeros_like(y)
  for o in range(3):
   tr=np.flatnonzero(fo!=o);he=np.flatnonzero(fo==o);fit,cal=train_test_split(tr,train_size=.75,random_state=42,stratify=y[tr,0]);im=SimpleImputer().fit(z[fit]);a,b,c=im.transform(z[fit]),im.transform(z[cal]),im.transform(z[he])
   for j in range(2):
    m=HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=15,l2_regularization=10,random_state=42).fit(a,y[fit,j]);pc=m.predict_proba(b)[:,1];t=max(np.unique(pc),key=lambda q:f1_score(y[cal,j],pc>=q));pred[he,j]=m.predict_proba(c)[:,1]>=t
  res.append({'mode':mode,'partial_f1':float(f1_score(y[:,0],pred[:,0])),'scale_f1':float(f1_score(y[:,1],pred[:,1]))})
 json.dump({'features':['centroid_discrepancy','occupancy_margin_range','fragmentation_discrepancy'],'rows':len(d),'results':res,'note':'split-isolated threshold screen; derived block uses existing supplied render measurements, no images or GPU.'},open(out/'results.json','w'),indent=2)
if __name__=='__main__':main()
