"""Bounded terminal dependency and immutable fold0 pool matched replay audit."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse,hashlib,json,subprocess,sys,tempfile,time
from pathlib import Path

def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def identity(pid):
 try:return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19]
 except FileNotFoundError:return None

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--wait',action='store_true');args=ap.parse_args()
 sources={'pool':Path('models_research/single19_siglip_pool_fold0'),'replay':Path('models_research/single19_siglip_metric_fold0_epoch1_replay')};pids=[444027,446972];initial={p:identity(p) for p in pids};deadline=time.monotonic()+7200
 if args.wait:
  while any(initial[p] is not None and identity(p)==initial[p] for p in pids):
   if time.monotonic()>deadline:raise TimeoutError('Two-hour dependency deadline')
   time.sleep(60)
 elif any(identity(p) for p in pids):print('PENDING: producer process active');return 2
 out=Path('reports/single19_pool_fold0_matched_independent')
 if out.exists():raise FileExistsError('Preserve previous immutable audit')
 import pandas as pd
 from sklearn.metrics import average_precision_score
 with tempfile.TemporaryDirectory(prefix='single19-pool-final-',dir='reports') as temporary:
  stage=Path(temporary);meta={};configs={}
  for arm,source in sources.items():
   sub=stage/arm;sub.mkdir();meta[arm]={}
   for name in ['history.json','config.json','oof_image_fold_0.csv']:
    content=(source/name).read_bytes();(sub/name).write_bytes(content);meta[arm][name]=hashlib.sha256(content).hexdigest()
   history=json.loads((sub/'history.json').read_text());assert len(history)==1 and history[0]['epoch']==1
   configs[arm]=json.loads((sub/'config.json').read_text())
  normalize=lambda c:{k:v for k,v in c.items() if k not in ['output','unfreeze_pool']}
  assert normalize(configs['pool'])==normalize(configs['replay'])
  assert configs['pool']['unfreeze_pool'] is True and configs['replay']['unfreeze_pool'] is False
  reports={}
  for name,baseline in [('matched',stage/'replay/oof_image_fold_0.csv'),('historical','models_siglip2_metric_finetune_v1/oof_image_fold_0.csv')]:
   target=stage/(name+'.json')
   subprocess.run([sys.executable,'scripts/compare_single_models.py','--fold','0','--baseline',str(baseline),'--candidate',str(stage/'pool/oof_image_fold_0.csv'),'--out',str(target)],check=True,timeout=120,stdout=subprocess.DEVNULL)
   r=json.loads(target.read_text());r['paths']['candidate']=str(out/'pool/oof_image_fold_0.csv')
   if name=='matched':r['paths']['baseline']=str(out/'replay/oof_image_fold_0.csv')
   target.write_text(json.dumps(r,indent=2)+'\n');reports[name]=r
  for arm,slot in [('pool','candidate'),('replay','baseline')]:
   score=json.loads((stage/arm/'history.json').read_text())[0]['metrics']['score']
   assert abs(reports['matched']['results'][slot]['same_rows_tuned']['score']-score)<1e-8
  labels=pd.read_csv('data/AIC_data/train.csv',dtype={'item_id':str}).set_index('item_id');aps={}
  for arm in sources:
   p=pd.read_csv(stage/arm/'oof_image_fold_0.csv',dtype={'item_id':str}).set_index('item_id');assert p.index.is_unique
   aps[arm]=float(average_precision_score(labels.loc[p.index,'OUTPUT:quality'],p['p_OUTPUT:quality']))
  for arm,source in sources.items():
   for name,digest in meta[arm].items():assert sha(source/name)==digest,'Source changed'
  summary={'hashes':meta,'source_head_sha256':sha(configs['pool']['head']),'quality_ap':aps,'matched_delta':reports['matched']['delta'],'matched_ci95':reports['matched']['paired_bootstrap_95'],'historical_delta':reports['historical']['delta'],'historical_ci95':reports['historical']['paired_bootstrap_95'],'replicated_direction_and_ap':reports['matched']['delta']>0 and aps['pool']>=aps['replay'],'note':'One executed epoch, scheduler horizon3; matched source/config apart from pool trainability. Historical best-of3 is secondary. Reused development fold and conditional paired bootstrap do not establish pristine generalization.'}
  (stage/'review.json').write_text(json.dumps(summary,indent=2)+'\n')
  stage.rename(out)
  for p in out.rglob('*'):
   if p.is_file():p.chmod(0o444)
  print(json.dumps(summary,indent=2),flush=True)
 return 0
if __name__=='__main__':raise SystemExit(main())
