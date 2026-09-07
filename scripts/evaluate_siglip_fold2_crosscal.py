"""Fail-closed crosscal evaluator for a future SigLIP fold-2 OOF cache."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_image_candidate import calibration_splits
from src.config import TARGET_COLUMNS
from src.metrics import competition_score,optimize_quality_blend,enforce_quality_consistency

def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p,ids):
 d=pd.read_csv(p,dtype={'item_id':str}).set_index('item_id');c=['p_'+x for x in TARGET_COLUMNS]
 if not d.index.is_unique or set(d.index)!=set(ids) or not set(c).issubset(d):raise ValueError('exact candidate ID/schema contract failed')
 a=d.loc[ids,c].to_numpy(float)
 if not np.isfinite(a).all() or ((a<0)|(a>1)).any():raise ValueError('probability contract failed')
 return a
def evaluate(y,p):
 out=np.zeros_like(y);rec=[]
 for fit,held in calibration_splits(y):
  a,r,t,_=optimize_quality_blend(y[fit],p[fit]);out[held]=enforce_quality_consistency(p[held],a,r)>=t;rec.append({'fit_rows':len(fit),'held_rows':len(held),'alpha':a,'rule':r,'thresholds':t.tolist(),'metrics':competition_score(y[held],out[held])})
 return competition_score(y,out),rec
def main():
 a=argparse.ArgumentParser();a.add_argument('--config',type=Path,required=True);z=a.parse_args();c=json.loads(z.config.read_text());out=Path(c['output'])
 if (out/'results.json').exists():raise FileExistsError('fresh output required')
 for key in ('candidate','baseline'):
  if not Path(c[key]).is_file():raise FileNotFoundError(f'{key} cache not available: {c[key]}')
 labels=pd.read_csv(c['labels'],dtype={'item_id':str}).set_index('item_id');folds=pd.read_csv(c['folds'],dtype={'item_id':str}).set_index('item_id');ids=labels.index[folds.loc[labels.index,'fold'].to_numpy()==2]
 if len(ids)!=2996:raise ValueError('fold2 rows contract')
 y=labels.loc[ids,TARGET_COLUMNS].to_numpy(np.int8);result=[]
 for key in ('baseline','candidate'):
  score,records=evaluate(y,load(Path(c[key]),ids));result.append({'name':key,'cross_calibrated_metrics':score,'splits':records})
 result[1]['delta']=result[1]['cross_calibrated_metrics']['score']-result[0]['cross_calibrated_metrics']['score']
 out.mkdir(parents=True,exist_ok=True);(out/'results.json').write_text(json.dumps({'rows':len(ids),'ids_sha256':hashlib.sha256('\n'.join(ids).encode()).hexdigest(),'sources':{k:{'path':c[k],'sha256':sha(c[k])} for k in ('baseline','candidate')},'results':result,'note':'Same fold-2 OOF crosscal; checkpoint/model selection may reuse development labels, not independent/LB evidence.'},indent=2)+'\n')
if __name__=='__main__':main()
