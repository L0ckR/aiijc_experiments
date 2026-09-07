"""Bounded one-worker CSR retime of the same 128 learning-fold meshes."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import argparse,hashlib,json,resource,subprocess,sys,time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.single19_topology import connected_patches,verify_patches


def worker(args):
    # Address-space cap is more conservative than an RSS cap and guarantees RSS<=2GiB.
    resource.setrlimit(resource.RLIMIT_AS,(args.memory_gib*2**30,args.memory_gib*2**30))
    started=time.monotonic();result={'item_id':args.item}
    try:
        with np.load(args.mesh,allow_pickle=False) as mesh:
            r,meta=connected_patches(mesh['vertices'],mesh['faces'],csr=True,max_faces=20_000_000)
            verify_patches(mesh['faces'],r)
            elapsed=time.monotonic()-started
            equality=None
            if args.compare:
                old,_=connected_patches(mesh['vertices'],mesh['faces'])
                equality=all(np.array_equal(old[k],r[k]) for k in r)
                if not equality:raise AssertionError('reference_mismatch')
        if args.arrays:np.savez(args.arrays,**r)
        result.update(ok=True,seconds=elapsed,reference_equal=equality,occupancy=float(r['mask'].mean()),full_patches=int(np.sum(r['mask'].sum(1)==64)),bytes=sum(v.nbytes for v in r.values()),array_sha256={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in r.items()},**meta)
    except Exception as error:result.update(ok=False,error=type(error).__name__+':'+str(error),seconds=time.monotonic()-started)
    result['peak_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    Path(args.record).write_text(json.dumps(result))


def main(args):
    from src.paths import build_file_index,resolve_split_dir
    baseline=json.loads(Path('reports/single19_topology_feasibility/results.json').read_text())
    ids=json.loads(Path('reports/single19_topology_feasibility/manifest.json').read_text())['ids']
    index=build_file_index(resolve_split_dir(Path('data/AIC_data'),'train'),'.npz')
    # Small real examples only: expensive reference full pass is not repeated.
    compare={r['item_id'] for r in sorted([r for r in baseline['records'] if r['ok']],key=lambda r:r['faces'])[:3]}
    out=Path('reports/single19_topology_csr');out.mkdir(exist_ok=False)
    records=[];start=time.monotonic()
    for i,item in enumerate(ids):
        path=out/(item+'.json');cmd=[sys.executable,__file__,'--worker','--item',item,'--mesh',str(index[item]),'--record',str(path)]
        if item in compare:cmd+=['--compare']
        begin=time.monotonic()
        try:
            p=subprocess.run(cmd,capture_output=True,text=True,timeout=60)
            r=json.loads(path.read_text()) if path.exists() else {'item_id':item,'ok':False,'error':'worker_exit_'+str(p.returncode)}
        except subprocess.TimeoutExpired:r={'item_id':item,'ok':False,'error':'worker_timeout_60s'}
        r['wall_seconds']=time.monotonic()-begin;records.append(r)
        if (i+1)%16==0:print(json.dumps({'processed':i+1,'elapsed':time.monotonic()-start}),flush=True)
    good=[r for r in records if r['ok']];lookup={r['item_id']:r for r in baseline['records'] if r['ok']}
    matched=[r for r in good if r['item_id'] in lookup]
    result={'requested':128,'processed':len(records),'passed':len(good),'elapsed_seconds':time.monotonic()-start,'peak_rss_mib':max(r.get('peak_rss_mib',0) for r in records),'address_space_cap_gib':2,'per_mesh_wall_cap_seconds':60,'worker_processes':1,'real_reference_comparisons':sum(r.get('reference_equal') is True for r in good),'records':records}
    if good:
        mean=np.mean([r['seconds'] for r in good]);wall=np.mean([r['wall_seconds'] for r in records])
        result.update(mean_seconds=float(mean),p95_seconds=float(np.quantile([r['seconds'] for r in good],.95)),mean_occupancy=float(np.mean([r['occupancy'] for r in good])),full_patch_fraction=sum(r['full_patches'] for r in good)/(32*len(good)),matched_reference_total_seconds=sum(lookup[r['item_id']]['seconds'] for r in matched),matched_csr_total_seconds=sum(r['seconds'] for r in matched),compact_3074_4workers_ideal_minutes=float(mean*3074/4/60),compact_3074_4workers_including_startup_minutes=float(wall*3074/4/60),compact_cache_gib=good[0]['bytes']*3074/2**30,full_8964_cache_gib=good[0]['bytes']*8964/2**30)
    (out/'results.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='records'}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--worker',action='store_true');p.add_argument('--item');p.add_argument('--mesh');p.add_argument('--record');p.add_argument('--compare',action='store_true');p.add_argument('--arrays');p.add_argument('--memory-gib',type=int,choices=[2,4],default=2);a=p.parse_args()
    worker(a) if a.worker else main(a)
