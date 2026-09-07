"""Export one fixed exploratory blend; fit only fold2 calibration, report no fitted score."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.config import TARGET_COLUMNS,SUBMISSION_COLUMNS
from src.metrics import optimize_quality_blend,enforce_quality_consistency

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(path,ids,exact=False):
 f=pd.read_csv(path,dtype={'item_id':str}).set_index('item_id');cols=['p_'+t for t in TARGET_COLUMNS]
 if not f.index.is_unique or list(f.columns)!=cols or not set(ids)<=set(f.index) or (exact and set(f.index)!=set(ids)):raise ValueError('Probability ID/column contract: '+path)
 a=f.loc[ids,cols].to_numpy(np.float64)
 if not np.isfinite(a).all() or a.min()<0 or a.max()>1:raise ValueError('Invalid probabilities: '+path)
 return a

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);args=ap.parse_args();c=json.loads(Path(args.config).read_text());out=Path(c['output'])
 if (out/'submission.csv').exists() or (out/'results.json').exists():raise FileExistsError('Fresh output required')
 if c['defect_weights']!=[.45,.45,.1] or c['quality_weights']!=[.5,.5,0.]:raise ValueError('Fixed recipe changed')
 sources={key:sha(path) for key,path in c['sources'].items()};labels=pd.read_csv(c['sources']['labels'],dtype={'item_id':str}).set_index('item_id');folds=pd.read_csv(c['sources']['folds'],dtype={'item_id':str}).set_index('item_id');near=pd.read_csv(c['sources']['near_oof'],dtype={'item_id':str}).set_index('item_id');ids=near.index
 if not labels.index.is_unique or not folds.index.is_unique or not ids.is_unique or len(ids)!=2996 or set(ids)!=set(folds.index[folds.fold==2]):raise ValueError('Exact2996fold2 calibration contract')
 test_ids=pd.read_csv(c['sources']['test_ids'],dtype={'item_id':str}).item_id
 if len(test_ids)!=669 or not test_ids.is_unique or set(test_ids)&set(labels.index):raise ValueError('669test IDs must be unique and disjoint fromtraining')
 y=labels.loc[ids,TARGET_COLUMNS].to_numpy(np.float64)
 if not np.isin(y,[0,1]).all():raise ValueError('Binarylabelsrequired')
 def mixture(stage,which_ids):
  arrays=[load(c['sources'][name+'_'+stage],which_ids,exact=stage=='test' or name=='near') for name in ['near','dino','stat']];p=sum(w*a for w,a in zip(c['defect_weights'],arrays));p[:,-1]=sum(w*a[:,-1] for w,a in zip(c['quality_weights'],arrays));return p
 cal=mixture('oof',ids);test=mixture('test',test_ids);alpha,rule,thresholds,_=optimize_quality_blend(y,cal);binary=(enforce_quality_consistency(test,alpha,rule)>=thresholds).astype(np.int8)
 if binary.shape!=(669,11) or not np.isin(binary,[0,1]).all():raise ValueError('Outputcontract')
 if sources!={key:sha(path) for key,path in c['sources'].items()}:raise ValueError('Source mutation duringexport')
 out.mkdir(parents=True,exist_ok=True);pd.DataFrame(test,index=pd.Index(test_ids,name='item_id'),columns=['p_'+x for x in TARGET_COLUMNS]).to_csv(out/'raw_probabilities.csv');pd.DataFrame(binary,index=pd.Index(test_ids,name='item_id'),columns=SUBMISSION_COLUMNS).to_csv(out/'submission.csv')
 result={'execution_status':'completed','exploratory_candidate':True,'calibration_rows':2996,'calibration_fold':2,'test_rows':669,'targets':SUBMISSION_COLUMNS,'alpha':float(alpha),'rule':rule,'thresholds':thresholds.tolist(),'defect_weights':c['defect_weights'],'quality_weights':c['quality_weights'],'source_sha256':sources,'config_sha256':sha(args.config),'script_sha256':sha(__file__),'submission_sha256':sha(out/'submission.csv'),'calibration_ids_sha256':hashlib.sha256('\n'.join(ids).encode()).hexdigest(),'test_order_sha256':hashlib.sha256('\n'.join(test_ids).encode()).hexdigest(),'positive_counts':dict(zip(SUBMISSION_COLUMNS,binary.sum(0).tolist())),'note':'All2996fold2labels used only to fit inference calibration. No in-sample calibration score is reported as validation; no LBupload, no fullfit. Historical paired local delta CI includeszero, andOOF/fullrefitdistributionmismatchremains.'};(out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'rows':669,'submission_sha256':result['submission_sha256'],'calibration_rows':2996,'exploratory_candidate':True}))
if __name__=='__main__':main()
