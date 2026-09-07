"""Exact OpenShape owner -> bounded CPU-only saved-result audit."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
import hashlib,json,time,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT)
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def identity(pid):
 try:
  p=Path('/proc')/str(pid);f=(p/'stat').read_text().rsplit(')',1)[1].split()
  return None if f[0]=='Z' else {'starttime':f[19],'cmd_sha256':sha(p/'cmdline')}
 except FileNotFoundError:return None
def main():
 pid=488474;expected=identity(pid);assert expected
 assert b'scripts/single19_openshape_watch.py' in Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
 prefix=Path('reports/single19_openshape_watch473879');prov=Path(str(prefix)+'_provenance.json');record=json.loads(prov.read_text());assert record['pid']==pid;provsha=sha(prov);pins=record['sha256'];assert all(sha(p)==h for p,h in pins.items())
 print(json.dumps({'stage':'waiting_exact_openshape_terminal','pid':pid,'identity':expected,'provenance_sha256':provsha}),flush=True);deadline=time.monotonic()+43200
 while True:
  current=identity(pid)
  if current is None:break
  assert current==expected,'PID reuse'
  s=json.loads(Path(str(prefix)+'_status.json').read_text());assert s['pid']==pid and s['stage']!='failed','Owner failed'
  if time.monotonic()>deadline:raise TimeoutError('12hour audit dependency deadline')
  time.sleep(60)
 s=json.loads(Path(str(prefix)+'_status.json').read_text());assert s['pid']==pid and s['stage']=='complete' and s['exitcode']==0
 assert sha(prov)==provsha and all(sha(p)==h for p,h in pins.items())
 import numpy as np,pandas as pd
 from sklearn.metrics import average_precision_score
 from src.config import TARGET_COLUMNS
 from src.metrics import competition_score,enforce_quality_consistency,optimize_quality_blend
 protocol=json.loads(Path('reports/single19_openshape_launch_protocol.json').read_text());src=Path(protocol['output']);package=Path(protocol['package']);dest=Path('reports/single19_openshape_independent');assert not dest.exists();status=json.loads((src/'status.json').read_text());assert status['stage']=='complete' and status['exitcode']==0
 m=json.loads((src/'artifacts_manifest.json').read_text());assert m['complete'] and m['package_manifest_sha256']==protocol['package_manifest_sha256'];assert len(m['files'])==13
 for n,e in m['files'].items():assert (src/n).stat().st_size==e['bytes'] and sha(src/n)==e['sha256']
 assert sha(package/'manifest.json')==protocol['package_manifest_sha256'];pm=json.loads((package/'manifest.json').read_text());assert all(sha(package/n)==h for n,h in pm['sha256'].items())
 fixed=json.loads(Path('reports/single19_metric_rank_control/manifest.json').read_text());ids=sum([fixed['parts'][k]['ids'] for k in ['train','calibration','screen']],[]);data=np.load(package/'data.npz');assert data['ids'].tolist()==ids
 labels=pd.read_csv('data/AIC_data/train.csv',dtype={'item_id':str}).set_index('item_id');assert np.array_equal(data['y'],labels.loc[ids,TARGET_COLUMNS].to_numpy());y=data['y'][2053:];pred={};runs={};recorded=json.loads((src/'results.json').read_text());assert len(recorded)==4
 for arm in ['frozen','full']:
  for seed in [42,43]:
   d=np.load(src/f'{arm}_{seed}.npz');assert d['ids'].tolist()==ids[1553:] and np.array_equal(d['labels'],data['y'][1553:]);assert d['probabilities'].shape==(1521,11) and np.isfinite(d['probabilities']).all()
   a,r,t,_=optimize_quality_blend(d['labels'][:500],d['probabilities'][:500]);assert a==float(d['quality_alpha']) and r==str(d['quality_rule']) and np.array_equal(t,d['thresholds'])
   pred[arm,seed]=enforce_quality_consistency(d['probabilities'][500:],a,r)>=t;metrics=competition_score(y,pred[arm,seed]);aps={k:float(average_precision_score(y[:,i],d['probabilities'][500:,i])) for i,k in enumerate(TARGET_COLUMNS)};old=next(v for v in recorded if v['arm']==arm and v['seed']==seed);assert metrics==old['metrics'] and aps==old['ap'];runs[arm,seed]={'arm':arm,'seed':seed,'metrics':metrics,'ap':aps}
 delta=[runs['full',s]['metrics']['score']-runs['frozen',s]['metrics']['score'] for s in [42,43]];apdelta={k:float(np.mean([runs['full',s]['ap'][k]-runs['frozen',s]['ap'][k] for s in [42,43]])) for k in TARGET_COLUMNS};target=float(np.mean([apdelta['OUTPUT:'+k] for k in ['open','intersection','lowpoly']]));absolute=float(np.mean([runs['full',s]['metrics']['score'] for s in [42,43]]));advance=bool(np.mean(delta)>=.30 and min(delta)>0 and apdelta['OUTPUT:quality']>=0 and target>0 and absolute>=13.47)
 rng=np.random.default_rng(20260906);values=[]
 for _ in range(200):
  ix=rng.integers(0,1021,1021);values.append(np.mean([competition_score(y[ix],pred['full',s][ix])['score']-competition_score(y[ix],pred['frozen',s][ix])['score'] for s in [42,43]]))
 ci=np.quantile(values,[.025,.975]).tolist();assert ci==json.loads((src/'paired_ci.json').read_text())['fixed_calibration_paired_percentile95'];assert advance==json.loads((src/'decision.json').read_text())['advance']
 result={'status':'verified','owner_identity':expected,'owner_provenance_sha256':provsha,'source_cache_package_pins':pins,'artifact_hashes':m,'mean_delta':float(np.mean(delta)),'per_seed_delta':delta,'mean_ap_delta':apdelta,'target_ap_delta':target,'mean_full_score':absolute,'ci95':ci,'advance':advance,'runs':list(runs.values()),'note':'Fixed calibration500 independently reoptimized, screen1021 evaluated; reused development split. All4 checkpoint hashes verified without loading GPU weights. No training by auditor.'}
 with tempfile.TemporaryDirectory(prefix='openshape-audit-',dir='reports') as tmp:
  stage=Path(tmp)
  for n in list(m['files'])+['artifacts_manifest.json','status.json']:
   if n.endswith('.pt'):continue
   (stage/n).write_bytes((src/n).read_bytes())
  (stage/'independent_review.json').write_text(json.dumps(result,indent=2)+'\n');stage.rename(dest)
  for p in dest.iterdir():p.chmod(0o444)
  dest.chmod(0o555)
 print(json.dumps({k:v for k,v in result.items() if k not in ['runs','source_cache_package_pins','artifact_hashes']}),flush=True)
if __name__=='__main__':main()
