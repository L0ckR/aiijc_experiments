"""Watch already-collected immutable local cloud snapshots; never contacts a kernel."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
import json,hashlib,subprocess,sys,tempfile,time
from pathlib import Path
import pandas as pd
from sklearn.metrics import average_precision_score
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT)
labels=pd.read_csv('data/AIC_data/train.csv',dtype={'item_id':str}).set_index('item_id');deadline=time.monotonic()+7200
previous=Path('outputs/single19_colab_ui_snapshots/20260906T165113_653107Z')
while time.monotonic()<deadline:
 for snapshot in sorted(Path('outputs/single19_colab_ui_snapshots').glob('*')):
  if not (snapshot/'snapshot.json').is_file():continue
  metadata=json.loads((snapshot/'snapshot.json').read_text());verified=metadata.get('verification',{})
  epochs=verified.get('completed_epochs',0)
  if epochs<2:continue
  destination=Path(f'reports/single19_colab_epoch{epochs}_independent')
  if destination.exists():previous=snapshot;continue
  for name,digest in metadata['sha256'].items():assert hashlib.sha256((snapshot/name).read_bytes()).hexdigest()==digest
  with tempfile.TemporaryDirectory(prefix='cloud-audit-',dir='reports') as directory:
   directory=Path(directory);comparisons={};aps={}
   for name,baseline in [('historical',Path('models_siglip2_metric_finetune_v1/oof_image_fold_0.csv')),('previous',previous/'oof_image_fold_0.csv')]:
    subprocess.run([sys.executable,'scripts/compare_single_models.py','--fold','0','--baseline',str(baseline),'--candidate',str(snapshot/'oof_image_fold_0.csv'),'--out',str(directory/(name+'.json'))],timeout=120,check=True,stdout=subprocess.DEVNULL)
    r=json.loads((directory/(name+'.json')).read_text());comparisons[name]={'delta':r['delta'],'paired_ci95':r['paired_bootstrap_95'],'candidate_crosscal':r['results']['candidate']['cross_calibrated'],'baseline_crosscal':r['results']['baseline']['cross_calibrated']}
    p=pd.read_csv(baseline,dtype={'item_id':str}).set_index('item_id');aps[name]=float(average_precision_score(labels.loc[p.index,'OUTPUT:quality'],p['p_OUTPUT:quality']))
   p=pd.read_csv(snapshot/'oof_image_fold_0.csv',dtype={'item_id':str}).set_index('item_id');aps['candidate']=float(average_precision_score(labels.loc[p.index,'OUTPUT:quality'],p['p_OUTPUT:quality']))
   summary={'snapshot':str(snapshot),'snapshot_sha256':hashlib.sha256((snapshot/'snapshot.json').read_bytes()).hexdigest(),'verification':verified,'comparisons':comparisons,'quality_ap':aps,'note':'History epoch count is completed training budget; OOF is best selected checkpoint, potentially an earlier epoch. Historical baseline is noflip best-of3; exact matched replay is pending/separate. No score19/generalization claim from reused development fold.'}
   (directory/'review.json').write_text(json.dumps(summary,indent=2)+'\n');directory.rename(destination)
   for path in destination.iterdir():path.chmod(0o444)
  gate=f"Cloud completed epochs: {epochs}; selected best epoch: {verified['selected_best_epoch']}. Crosscal: {comparisons['historical']['candidate_crosscal']['score']:.9f}; historical delta {comparisons['historical']['delta']:+.9f}, paired95%CI {comparisons['historical']['paired_ci95']}. Quality AP {aps['candidate']:.9f}. See {destination}/review.json. Reused development fold; selected checkpoint budget disclosed.\n"
  target=Path('reports/single19_colab_latest_gate.md');temporary=target.with_suffix('.tmp');temporary.write_text(gate);temporary.replace(target)
  print(json.dumps(summary),flush=True);previous=snapshot
  if verified.get('training_complete'):raise SystemExit(0)
 time.sleep(30)
raise TimeoutError('Local cloud epoch audit dependency exceeded2hours')
