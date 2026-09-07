"""Preserve the completed pool epoch before the slower matched control finishes."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
import hashlib,json,subprocess,sys,tempfile,time
from pathlib import Path
import pandas as pd
from sklearn.metrics import average_precision_score
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT)
source=Path('models_research/single19_siglip_pool_fold0');out=Path('reports/single19_pool_fold0_preliminary_independent');deadline=time.monotonic()+5400
while not Path('reports/single19_siglip_pool_fold0_comparison.json').exists():
 if time.monotonic()>deadline:raise TimeoutError('Pool final comparison readiness exceeded90minutes')
 if not Path('/proc/444027').exists() and not (source/'oof_image_fold_0.csv').exists():raise RuntimeError('Pool terminated without predictions')
 time.sleep(60)
assert not out.exists()
with tempfile.TemporaryDirectory(prefix='pool0-preliminary-',dir='reports') as temp:
 temp=Path(temp);hashes={}
 for name in ['history.json','config.json','oof_image_fold_0.csv']:
  content=(source/name).read_bytes();(temp/name).write_bytes(content);hashes[name]=hashlib.sha256(content).hexdigest()
 history=json.loads((temp/'history.json').read_text());assert len(history)==1 and history[0]['epoch']==1
 baseline='models_siglip2_metric_finetune_v1/oof_image_fold_0.csv'
 subprocess.run([sys.executable,'scripts/compare_single_models.py','--fold','0','--baseline',baseline,'--candidate',str(temp/'oof_image_fold_0.csv'),'--out',str(temp/'comparison.json')],timeout=120,check=True,stdout=subprocess.DEVNULL)
 r=json.loads((temp/'comparison.json').read_text());assert abs(r['results']['candidate']['same_rows_tuned']['score']-history[0]['metrics']['score'])<1e-8;r['paths']['candidate']=str(out/'oof_image_fold_0.csv');(temp/'comparison.json').write_text(json.dumps(r,indent=2)+'\n')
 labels=pd.read_csv('data/AIC_data/train.csv',dtype={'item_id':str}).set_index('item_id');aps={}
 for name,path in [('historical',baseline),('pool',temp/'oof_image_fold_0.csv')]:
  p=pd.read_csv(path,dtype={'item_id':str}).set_index('item_id');assert p.index.is_unique;aps[name]=float(average_precision_score(labels.loc[p.index,'OUTPUT:quality'],p['p_OUTPUT:quality']))
 for name,digest in hashes.items():assert hashlib.sha256((source/name).read_bytes()).hexdigest()==digest
 summary={'hashes':hashes,'quality_ap':aps,'crosscal':r['results']['candidate']['cross_calibrated'],'delta':r['delta'],'ci95':r['paired_bootstrap_95'],'note':'Preliminary pool epoch1 vs historical best-of3. Exact epoch1 replay still pending; this cannot establish strict matched replication.'}
 (temp/'review.json').write_text(json.dumps(summary,indent=2)+'\n');temp.rename(out)
 for p in out.iterdir():p.chmod(0o444)
 print(json.dumps(summary),flush=True)
