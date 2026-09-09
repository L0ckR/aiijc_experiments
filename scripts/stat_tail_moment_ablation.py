import argparse,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from catboost import CatBoostClassifier
from src.tabular_pipeline import assemble,cleaned_geometry,FeatureCleaner
from src.config import TARGET_COLUMNS
from src.block_calibration_v2 import fit_block_calibration_v2,apply_block_calibration_v2
def main():
 a=argparse.ArgumentParser();a.add_argument('--config',type=Path,required=True);q=a.parse_args();c=json.load(open(q.config));out=q.config.parent
 m=json.load(open(c['manifest']));parts=m['parts'];ids={k:parts[k]['ids'] for k in ('train','calibration','screen')};lab=pd.read_csv(Path(c['data_root'])/'train.csv',dtype={'item_id':str}).set_index('item_id');f,_,_=assemble(Path(c['data_root']),'train');f=cleaned_geometry(f);rec=[]
 for arm,z in c['arms'].items():
  cols=[x for x in f if not any(x.endswith(s) for s in z['exclude_suffixes'])]
  for seed in c['seeds']:
   cl=FeatureCleaner().fit(f.loc[ids['train'],cols]);xtr=cl.transform(f.loc[ids['train']]);xc=cl.transform(f.loc[ids['calibration']]);xh=cl.transform(f.loc[ids['screen']]);ytr=lab.loc[ids['train'],TARGET_COLUMNS].to_numpy('i1');yc=lab.loc[ids['calibration'],TARGET_COLUMNS].to_numpy('i1');
   model=CatBoostClassifier(loss_function='MultiLogloss',iterations=300,depth=6,learning_rate=.05,l2_leaf_reg=10,random_seed=seed,thread_count=4,verbose=False,allow_writing_files=False);model.fit(xtr,ytr);pc=model.predict_proba(xc);ph=model.predict_proba(xh);recipe=fit_block_calibration_v2(yc,pc,pc[:,:10]);b=apply_block_calibration_v2(ph,ph[:,:10],recipe);rec.append({'arm':arm,'seed':seed,'columns':len(cl.columns),'binary':b.tolist(),'raw_quality':ph[:,10].tolist()})
 (out/'results.json').write_text(json.dumps({'status':'completed','records':rec},indent=2))
if __name__=='__main__':main()
