import sys;sys.path.insert(0,'.')
import json,numpy as np,pandas as pd
from pathlib import Path
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score
from src.config import TARGET_COLUMNS
from src.metrics import competition_score
r=Path('experiments/ensembles/reports/20260907_render_anomaly_current_stack_partialscale_r01');base=np.load('experiments/ensembles/reports/20260907_current_full_stacking_fold0_r01/predictions.npz');sp=np.load('experiments/ensembles/reports/20260907_current_full_stacking_fold0_r01/splits.npz');ids=base['item_id'].astype(str);y=base['y'];d=pd.read_csv('data/AIC_data/train_stat_v1.csv',dtype={'item_id':str}).set_index('item_id').loc[ids]
def B(d):
 v=lambda n:np.column_stack([d[f'render_view{i}_{n}'] for i in range(6)]);o=v('occupancy');x=v('center_x');z=v('center_y');c=v('components');l=v('largest');return np.c_[x.std(1),z.std(1),np.ptp(x,axis=1),np.ptp(z,axis=1),np.minimum(o,1-o).min(1),np.ptp(o,axis=1),np.ptp(c,axis=1),c.std(1),np.ptp(l,axis=1),np.abs(c-l).mean(1)]
x=B(d);out=[]
for seed in (42,43):
 b=base[f'baseline_s{seed}'];control=b.copy();cand=b.copy();rec=[]
 for o in range(3):
  fit=sp[f'o{o}_s{seed}_fit'];cal=sp[f'o{o}_s{seed}_cal'];he=sp[f'o{o}_s{seed}_held'];im=SimpleImputer().fit(x[fit]);a,cc,h=im.transform(x[fit]),im.transform(x[cal]),im.transform(x[he])
  for j in (6,7):
   m=HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=15,l2_regularization=10,random_state=seed).fit(a,y[fit,j]);pc=m.predict_proba(cc)[:,1];t=max(np.unique(pc),key=lambda q:f1_score(y[cal,j],pc>=q));cand[he,j]=m.predict_proba(h)[:,1]>=t
  rec.append({'outer':o,'partial_f1':float(f1_score(y[he,6],cand[he,6])),'scale_f1':float(f1_score(y[he,7],cand[he,7]))})
 out.append({'seed':seed,'baseline':competition_score(y,b),'candidate':competition_score(y,cand),'delta':competition_score(y,cand)['score']-competition_score(y,b)['score'],'per_outer':rec,'partial_delta':float(f1_score(y[:,6],cand[:,6])-f1_score(y[:,6],b[:,6])),'scale_delta':float(f1_score(y[:,7],cand[:,7])-f1_score(y[:,7],b[:,7])),'zero_change_fallback':bool(np.array_equal(control,b))})
np.savez_compressed(r/'predictions.npz',item_id=ids,y=y);json.dump({'results':out,'note':'partial/scale only; baseline current stack predictions frozen, split fit/cal/held preserved.'},open(r/'results.json','w'),indent=2)
