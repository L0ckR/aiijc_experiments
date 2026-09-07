"""Independent saved-result acceptance replay; no training and no GPU."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]));os.chdir(Path(__file__).resolve().parents[1])
import numpy as np,pandas as pd
from sklearn.metrics import average_precision_score
from src.metrics import competition_score,optimize_quality_blend,enforce_quality_consistency
from src.config import TARGET_COLUMNS
p=Path('reports/single19_visual_geometry_aux');sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
manifest=json.loads((p/'artifacts_manifest.json').read_text());assert all(sha(p/n)==h for n,h in manifest['sha256'].items())
protocol=json.loads((p/'protocol.json').read_text());assert all(sha(n)==h for n,h in protocol['source_sha256'].items())
parts=json.loads(Path('reports/single19_metric_rank_control/manifest.json').read_text())['parts'];ids=sum([parts[k]['ids'] for k in ['train','calibration','screen']],[]);assert len(set(ids))==3074
rawpath=Path('data/AIC_data/train_features.csv');assert sha(rawpath)==protocol['primitive_source_sha256'];frame=pd.read_csv(rawpath);assert frame.item_id.is_unique
raw=frame.set_index('item_id').loc[ids,protocol['primitive_columns']].to_numpy(dtype=np.float64);raw[~np.isfinite(raw)]=np.nan
saved=np.load(p/'aux_targets.npz');assert saved['ids'].tolist()==ids;np.testing.assert_array_equal(raw,saved['raw'])
median=np.nanmedian(raw[:1553],0);filled=np.where(np.isfinite(raw),raw,median);mean=filled[:1553].mean(0);std=filled[:1553].std(0).clip(1e-6);target=((filled-mean)/std).clip(-5,5).astype(np.float32)
for name,value in [('median',median),('mean',mean),('std',std),('targets',target)]:np.testing.assert_allclose(value,saved[name],rtol=1e-12 if name!='targets' else 1e-6,atol=1e-12 if name!='targets' else 1e-7)
# Also compare labels to the producer's independent raw-label table.
labels=pd.read_csv('data/AIC_data/train.csv').set_index('item_id').loc[ids,TARGET_COLUMNS].to_numpy()
rows=json.loads((p/'results.json').read_text());bins={}
for row in rows:
 d=np.load(p/f"{row['arm']}_{row['seed']}.npz");assert d['ids'].tolist()==ids[1553:];y=d['labels'];np.testing.assert_array_equal(y,labels[1553:]);pr=d['probabilities']
 a,r,t,_=optimize_quality_blend(y[:500],pr[:500]);assert a==float(d['alpha']) and r==str(d['rule']);np.testing.assert_array_equal(t,d['thresholds']);binary=enforce_quality_consistency(pr[500:],a,r)>=t
 assert competition_score(y[500:],binary)==row['metrics']
 for i,name in enumerate(TARGET_COLUMNS):assert average_precision_score(y[500:,i],pr[500:,i])==row['ap'][name]
 bins[row['arm'],row['seed']]=binary
lookup={(r['arm'],r['seed']):r for r in rows};delta=[];ap=[]
for s in [42,43]:
 assert lookup['zero',s]['initial_sha256']==lookup['aux',s]['initial_sha256']
 delta.append(lookup['aux',s]['metrics']['score']-lookup['zero',s]['metrics']['score']);ap.append(lookup['aux',s]['ap']['OUTPUT:quality']-lookup['zero',s]['ap']['OUTPUT:quality'])
rng=np.random.default_rng(20260906);values=[]
for _ in range(1000):
 ix=rng.integers(0,1021,1021);values.append(np.mean([competition_score(labels[2053:][ix],bins['aux',s][ix])['score']-competition_score(labels[2053:][ix],bins['zero',s][ix])['score'] for s in [42,43]]))
decision=json.loads((p/'decision.json').read_text());assert decision['mean_delta']==np.mean(delta) and decision['quality_ap_deltas']==ap;assert decision['ci95']==np.quantile(values,[.025,.975]).tolist();assert not decision['advance']
report={'status':'pass','reviewer':'metric_audit independent numerical replay of saved producer results; same agent authored producer','artifact_manifest_sha256':sha(p/'artifacts_manifest.json'),'checks':['all artifacts/source hashes','raw primitive CSV ID alignment','raw label equality','train-only target median/mean/std/clip independently reconstructed; float64 tolerance1e-12 and float32targets1e-7','calibration-only thresholds recomputed','all4 score and11-label AP exact','bothseedinitialhashes','1000 paired bootstrap exactly reproduced'],'decision':decision,'advance':False,'no_training':True,'no_gpu':True}
out=Path('reports/single19_visual_geometry_aux_independent_review.json');assert not out.exists();out.write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
