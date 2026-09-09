"""Describe quality/defect binary consistency in frozen stack7 predictions."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.metrics import competition_score
from src.config import TARGET_COLUMNS

def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def table(y,b,fold,which):
 qy=y[:,-1];qb=b[:,-1];anyp=b[:,:10].any(1); rows=[]
 for f in (-1,0,1,2):
  m=np.ones(len(y),bool) if f<0 else fold==f
  for name,truth,pred in [('TP',1,1),('TN',0,0),('FP',0,1),('FN',1,0)]:
   z=m&(qy==truth)&(qb==pred); n=int(z.sum())
   rows.append({'scope':which,'outer_fold':f,'quality_cell':name,'rows':n,
                'predicted_any_defect':int(np.sum(z&anyp)),'predicted_no_defect':int(np.sum(z&~anyp)),
                'fraction_predicted_any_defect':None if n==0 else float(np.mean(anyp[z]))})
 return rows

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);a=ap.parse_args();c=json.loads(a.config.read_text())
 for p,h in c['input_sha256'].items():
  if sha(p)!=h:raise ValueError('pinned input changed: '+p)
 out=Path(c['output']);out.mkdir(parents=True,exist_ok=False)
 with np.load(c['predictions'],allow_pickle=False) as z:
  ids=z['item_id'].astype(str);y=z['labels'].astype(np.int8);b=z['stack7_binary'].astype(np.int8);fold=z['outer_fold'].astype(int)
 if y.shape!=(len(ids),11) or b.shape!=y.shape:raise ValueError('shape mismatch')
 rows=table(y,b,fold,'stack7')
 count=y[:,:10].sum(1); qfp=(y[:,-1]==0)&(b[:,-1]==1); singleton=qfp&(count==1)
 true_index=np.argmax(y[:,:10],axis=1); recognized=b[np.arange(len(b)),true_index].astype(bool)
 perdef=[]
 for j in range(10):
  m=singleton&(true_index==j);perdef.append({'label':TARGET_COLUMNS[j],'rows':int(m.sum()),'true_defect_predicted_positive':int(np.sum(m&recognized)),
                                            'missed_true_defect':int(np.sum(m&~recognized))})
 hard=b.copy();hard[:,-1]=(~b[:,:10].any(1)).astype(np.int8)
 result={'status':'completed','rows':len(ids),'contingency':rows,
         'singleton_quality_fp':{'rows':int(singleton.sum()),'true_defect_predicted_positive':int(np.sum(singleton&recognized)),
                                 'missed_true_defect':int(np.sum(singleton&~recognized)),'per_defect':perdef},
         'fixed_hard_or_diagnostic':{'baseline':competition_score(y,b),'hard_or':competition_score(y,hard),
           'delta':float(competition_score(y,hard)['score']-competition_score(y,b)['score']),
           'changed_quality_rows':int(np.sum(hard[:,-1]!=b[:,-1])),
           'interpretation':'Historical diagnostic only; no fit, selection, or promotion.'},
         'config_sha256':sha(a.config),'runner_sha256':sha(__file__),
         'limitations':['Posthoc diagnostic on reused development OOF.','Hard-OR is historical and is not a new method or candidate.']}
 (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
