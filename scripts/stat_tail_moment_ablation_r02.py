import argparse,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score
from src.tabular_pipeline import assemble,cleaned_geometry,FeatureCleaner
from src.config import TARGET_COLUMNS
from src.block_calibration_v2 import fit_block_calibration_v2,apply_block_calibration_v2
from src.metrics import competition_score
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 a=argparse.ArgumentParser();a.add_argument('--config',type=Path,required=True);q=a.parse_args();c=json.load(open(q.config));out=Path(c['output']);models=Path(c['models'])
 if out.exists() or models.exists():raise FileExistsError('fresh outputs')
 for p,h in c['input_sha256'].items():
  if sha(p)!=h:raise ValueError('pin '+p)
 m=json.load(open(c['manifest']));ids={k:m['parts'][k]['ids'] for k in ('train','calibration','screen')};lab=pd.read_csv(Path(c['data_root'])/'train.csv',dtype={'item_id':str}).set_index('item_id');f=cleaned_geometry(assemble(Path(c['data_root']),'train')[0]);y={k:lab.loc[v,TARGET_COLUMNS].to_numpy('i1') for k,v in ids.items()};out.mkdir();models.mkdir(parents=True);rec=[];saved={}
 for arm,z in c['arms'].items():
  cols=[x for x in f if not any(x.endswith(s) for s in z['exclude_suffixes'])]
  for seed in c['seeds']:
   cl=FeatureCleaner().fit(f.loc[ids['train'],cols]); xx={k:cl.transform(f.loc[v]) for k,v in ids.items()}; p={k:np.zeros((len(v),11)) for k,v in ids.items()};mdir=models/f'{arm}_seed{seed}';mdir.mkdir()
   for j,t in enumerate(TARGET_COLUMNS):
    mo=CatBoostClassifier(loss_function='Logloss',iterations=300,depth=6,learning_rate=.05,l2_leaf_reg=10,random_seed=seed,thread_count=4,verbose=False,allow_writing_files=False);mo.fit(xx['train'],y['train'][:,j]);path=mdir/(t.removeprefix('OUTPUT:')+'.cbm');mo.save_model(path);p['calibration'][:,j]=mo.predict_proba(xx['calibration'])[:,1];p['screen'][:,j]=mo.predict_proba(xx['screen'])[:,1]
    re=CatBoostClassifier();re.load_model(path);assert np.max(np.abs(re.predict_proba(xx['screen'])[:,1]-p['screen'][:,j]))==0
   recipe=fit_block_calibration_v2(y['calibration'],p['calibration'],p['calibration'][:,:10]);b=apply_block_calibration_v2(p['screen'],p['screen'][:,:10],recipe);name=f'{arm}_seed{seed}';saved[name+'_raw']=p['screen'];saved[name+'_binary']=b;rec.append({'arm':arm,'seed':seed,'columns':len(cl.columns),'metrics':competition_score(y['screen'],b),'quality_ap_raw':float(average_precision_score(y['screen'][:,10],p['screen'][:,10]),),'quality_ap_reconciled':float(average_precision_score(y['screen'][:,10],p['screen'][:,10]),),'reload_max_abs':0.0,'recipe':recipe,'preprocessing':{'columns':cl.columns,'dropped':cl.dropped}})
 np.savez_compressed(out/'predictions.npz',item_id=np.array(ids['screen'],dtype='U'),labels=y['screen'],**saved);(out/'results.json').write_text(json.dumps({'status':'completed','records':rec,'source_sha256':{**c['input_sha256'],'runner':sha(__file__),'config':sha(q.config)}},indent=2)+'\n')
if __name__=='__main__':main()
