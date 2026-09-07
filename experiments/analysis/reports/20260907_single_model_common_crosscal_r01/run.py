import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import numpy as np,pandas as pd
from sklearn.metrics import f1_score
from src.config import TARGET_COLUMNS
from src.metrics import competition_score,optimize_thresholds
from scripts.evaluate_image_candidate import calibration_splits
P=Path(__file__).resolve().parent
SOURCES=[('siglip_metric',0,'experiments/siglip/models/models_siglip2_metric_finetune_v1/oof_image_fold_0.csv'),('siglip_reflection_epoch1',0,'outputs/single19_colab_ui_snapshots/20260906T165113_653107Z/oof_image_fold_0.csv')]+[('dino_bce',f,f'experiments/dino/models/20260907_dino_full_oof_fold{f}_s42_r01/finetune/oof_image_fold_{f}.csv') for f in [1,2]]
labels=pd.read_csv('data/AIC_data/train.csv').set_index('item_id');folds=pd.read_csv('experiments/baseline_and_other/models/models/folds.csv').set_index('item_id');records=[];arrays={};sources={}
for name,fold,path in SOURCES:
 ids=labels.index[folds.loc[labels.index,'fold']==fold];df=pd.read_csv(path).set_index('item_id');assert df.index.is_unique and set(df.index)==set(ids);y=labels.loc[ids,TARGET_COLUMNS].to_numpy(int);p=df.loc[ids,['p_'+c for c in TARGET_COLUMNS]].to_numpy(float);assert np.isfinite(p).all();pred=np.zeros_like(y);coverage=np.zeros(len(y),int);parts=[]
 for outer,(cal,held) in enumerate(calibration_splits(y)):
  assert not set(cal)&set(held);t=optimize_thresholds(y[cal],p[cal]);pred[held]=p[held]>=t;coverage[held]+=1;parts.append({'outer':outer,'cal_rows':len(cal),'held_rows':len(held),'thresholds':t.tolist(),'metrics':competition_score(y[held],pred[held])})
 assert (coverage==1).all();key=f'{name}_fold{fold}';arrays[key+'_ids']=ids.to_numpy(str);arrays[key+'_y']=y;arrays[key+'_pred']=pred;f=f1_score(y,pred,average=None,zero_division=0);weights=np.r_[10*y[:,:-1].sum(0)/y[:,:-1].sum(),10]
 records.append({'name':name,'fold':fold,'rows':len(y),'source':path,'metrics':competition_score(y,pred),'per_label':{c:{'f1':float(f[j]),'support':int(y[:,j].sum()),'score_contribution':float(f[j]*weights[j])} for j,c in enumerate(TARGET_COLUMNS)},'parts':parts});sources[path]=hashlib.sha256(Path(path).read_bytes()).hexdigest()
a=arrays['siglip_metric_fold0_pred'];b=arrays['siglip_reflection_epoch1_fold0_pred'];y=arrays['siglip_metric_fold0_y'];rng=np.random.default_rng(20260907);delta=[]
for _ in range(500):
 ix=rng.integers(0,len(y),len(y));delta.append(competition_score(y[ix],b[ix])['score']-competition_score(y[ix],a[ix])['score'])
result={'protocol':'Existingcalibration_splits3partsseed2026; rawprobabilities fixedalpha1/noqualityconsistency; optimize_thresholds calonly. No alpha/rule/hyperparameter grid.','runs':records,'reflection_minus_metric_fold0':{'delta':records[1]['metrics']['score']-records[0]['metrics']['score'],'conditional_bootstrap95':np.quantile(delta,[.025,.975]).tolist(),'bootstrap':500,'seed':20260907},'missing':'No verified reflectionepoch1 fold1 source found; not substituted with pool/BCE/reflectionfinal.','decision':'No >19. No across-fold candidate ranking; conditionaldevelopment comparison only.','training':False,'gpu':False,'source_sha256':sources}
np.savez_compressed(P/'predictions.npz',**arrays);(P/'results.json').write_text(json.dumps(result,indent=2)+'\n');print([(r['name'],r['fold'],r['metrics']['score']) for r in records]);print(result['reflection_minus_metric_fold0'])
