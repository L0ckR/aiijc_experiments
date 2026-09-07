"""128 train-fold meshes only; no GPU, model fitting or full extraction."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='2'
import csv,hashlib,json,resource,sys,time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.paths import build_file_index,resolve_split_dir
from src.single19_topology import connected_patches,verify_patches

resume='--resume' in sys.argv
out=Path('reports/single19_topology_feasibility');out.mkdir(exist_ok=resume)
previous=json.loads((out/'results.json').read_text()) if resume else None
rows=list(csv.DictReader(open('models/folds.csv')))
# Fold2 exclusively, labels never read. Fixed hash rank avoids filename-prefix sampling.
train=[r['item_id'] for r in rows if int(r['fold'])==2]
chosen=sorted(train,key=lambda s:hashlib.sha256(('single19-topology42:'+s).encode()).digest())[:128]
index=build_file_index(resolve_split_dir(Path('data/AIC_data'),'train'),'.npz')
(out/'manifest.json').write_text(json.dumps({'ids':chosen,'train_fold':2,'excluded_folds':[0,1],'patches':32,'width':64,'seed':42},indent=2))
records=previous['records'] if previous else [];already={r['item_id'] for r in records};started=time.monotonic()
for k,item in enumerate(chosen):
    if item in already:continue
    if time.monotonic()-started>300:break
    begin=time.monotonic()
    try:
        with np.load(index[item],allow_pickle=False) as mesh:
            result,meta=connected_patches(mesh['vertices'],mesh['faces'])
            verify_patches(mesh['faces'],result)
        records.append(dict(item_id=item,ok=True,seconds=time.monotonic()-begin,occupancy=float(result['mask'].mean()),full_patches=int(np.sum(result['mask'].sum(1)==64)),bytes=sum(a.nbytes for a in result.values()),**meta))
        if k==0:np.savez_compressed(out/'example.npz',**result)
    except Exception as error:
        records.append(dict(item_id=item,ok=False,error=type(error).__name__+':'+str(error),seconds=time.monotonic()-begin))
    if (k+1)%16==0:print(json.dumps({'done':k+1,'seconds':time.monotonic()-started}),flush=True)
valid=[r for r in records if r['ok']]
summary={'requested':128,'processed':len(records),'passed':len(valid),'elapsed_seconds':time.monotonic()-started+(previous['elapsed_seconds'] if previous else 0),'peak_rss_mib':max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,previous['peak_rss_mib'] if previous else 0),'full_extraction_run':False,'training_run':False,'records':records}
if valid:
    summary.update(mean_seconds=float(np.mean([r['seconds'] for r in valid])),p95_seconds=float(np.quantile([r['seconds'] for r in valid],.95)),mean_occupancy=float(np.mean([r['occupancy'] for r in valid])),median_occupancy=float(np.median([r['occupancy'] for r in valid])),full_patch_fraction=sum(r['full_patches'] for r in valid)/(32*len(valid)),estimated_8964_cpu_hours=sum(r['seconds'] for r in valid)/len(valid)*8964/3600,estimated_8964_cache_gib=valid[0]['bytes']*8964/2**30)
(out/'results.json').write_text(json.dumps(summary,indent=2));print(json.dumps({k:v for k,v in summary.items() if k!='records'}),flush=True)
