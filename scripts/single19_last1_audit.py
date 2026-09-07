"""Immutable CPU audit of completed last1 fold1, with two individual controls."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='2'
import json,hashlib,subprocess,sys,tempfile
from pathlib import Path
import pandas as pd
from sklearn.metrics import average_precision_score
source=Path('models_research/single19_siglip_last1_fold1');out=Path('reports/single19_last1_fold1_independent');assert not out.exists()
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
with tempfile.TemporaryDirectory(prefix='last1-audit-',dir='reports') as temp:
 temp=Path(temp);hashes={}
 for name in ['config.json','history.json','oof_image_fold_1.csv']:
  (temp/name).write_bytes((source/name).read_bytes());hashes[name]=sha(temp/name)
 config=json.loads((temp/'config.json').read_text());history=json.loads((temp/'history.json').read_text());assert len(history)==1 and history[0]['epoch']==1
 assert config['epochs']==3 and config['stop_after_epochs']==1 and config['unfreeze_blocks']==1 and not config['unfreeze_pool']
 labels=pd.read_csv('data/AIC_data/train.csv',dtype={'item_id':str}).set_index('item_id');results={};aps={};configs={}
 for label,path in [('metric','reports/single19_metric_fold1_epoch1'),('pool','reports/single19_pool_fold1_independent')]:
  baseline=Path(path);subprocess.run([sys.executable,'scripts/compare_single_models.py','--fold','1','--baseline',str(baseline/'oof_image_fold_1.csv'),'--candidate',str(temp/'oof_image_fold_1.csv'),'--out',str(temp/(label+'.json'))],stdout=subprocess.DEVNULL,check=True,timeout=120)
  r=json.loads((temp/(label+'.json')).read_text());r['paths']['candidate']=str(out/'oof_image_fold_1.csv');(temp/(label+'.json')).write_text(json.dumps(r,indent=2)+'\n');results[label]={'delta':r['delta'],'ci95':r['paired_bootstrap_95'],'per_label_f1_delta':{c:r['results']['candidate']['per_label_f1'][c]-v for c,v in r['results']['baseline']['per_label_f1'].items()}}
  assert abs(r['results']['candidate']['same_rows_tuned']['score']-history[0]['metrics']['score'])<1e-8
  p=pd.read_csv(baseline/'oof_image_fold_1.csv',dtype={'item_id':str}).set_index('item_id');aps[label]=float(average_precision_score(labels.loc[p.index,'OUTPUT:quality'],p['p_OUTPUT:quality']))
  configsource=baseline/'config.json'
  if label=='metric':
   configsource=Path('reports/single19_metric_fold1_final/config.json')
   assert sha(baseline/'oof_image_fold_1.csv')==sha(configsource.parent/'oof_image_fold_1.csv')
  bc=json.loads(configsource.read_text());defaults={'unfreeze_pool':False,'normal_flip':False,'stop_after_epochs':None,'gpu_memory_gib':None}
  for k,v in defaults.items():bc.setdefault(k,v)
  configs[label]={k:[bc.get(k),config.get(k)] for k in set(bc)|set(config) if bc.get(k)!=config.get(k)}
  assert set(configs[label])<=({'output','unfreeze_blocks','stop_after_epochs','gpu_memory_gib'} if label=='metric' else {'output','unfreeze_blocks','unfreeze_pool'})
 p=pd.read_csv(temp/'oof_image_fold_1.csv',dtype={'item_id':str}).set_index('item_id');assert p.index.is_unique;aps['last1']=float(average_precision_score(labels.loc[p.index,'OUTPUT:quality'],p['p_OUTPUT:quality']))
 for name,digest in hashes.items():assert sha(source/name)==digest
 summary={'source':str(source),'sha256':hashes,'source_head_sha256':sha(config['head']),'epochs_executed':1,'scheduler_horizon':3,'config_differences':configs,'quality_ap':aps,'metrics':r['results']['candidate'],'comparisons':results,'note':'Primary causal contrast last1 vs last4 metric, both pool frozen. Last1 vs last4+pool changes two modules and is model ranking only. Metric epoch1 snapshot has no config: use completed run config after exact equality of best epoch1 OOF hashes. Immutable samefold development OOF, conditional paired200bootstrap.'}
 (temp/'review.json').write_text(json.dumps(summary,indent=2)+'\n');temp.rename(out)
 for p in out.iterdir():p.chmod(0o444)
 print(json.dumps(summary,indent=2))
