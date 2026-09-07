"""Resume verified compact rows; four 2GiB workers, then one 4GiB oversized worker."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import concurrent.futures as cf
import hashlib,json,subprocess,sys,time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.single19_topology_extract_compact import validate_parts,sha,MANIFEST
from src.paths import build_file_index,resolve_split_dir

out=Path('data/single19_topology_compact');report=Path('reports/single19_topology_compact')
if (out/'complete.json').exists():raise RuntimeError('Already complete')
large=json.loads(Path('reports/single19_topology_largest.json').read_text())
if not large['ok']:raise RuntimeError('Largest feasibility failed')
ids=validate_parts()
if json.loads((out/'ids.json').read_text())!=ids:raise ValueError('Resume ID mismatch')
arrays={k:np.load(out/(k+'.npy'),mmap_mode='r+') for k in ('features','mask','adjacency','face_ids')}
counts=json.loads(Path('reports/single19_topology_compact_face_counts.json').read_text())
index=build_file_index(resolve_split_dir(Path('data/AIC_data'),'train'),'.npz')
done=set();recovered=0
for i,item in enumerate(ids):
    p=report/(item+'.json')
    if not p.exists():continue
    r=json.loads(p.read_text())
    if not r['ok']:continue
    valid=all(hashlib.sha256(arrays[k][i].tobytes()).hexdigest()==r['array_sha256'][k] for k in arrays)
    if not valid and (report/(item+'.npz')).exists():
        with np.load(report/(item+'.npz')) as saved:
            if not all(hashlib.sha256(saved[k].tobytes()).hexdigest()==r['array_sha256'][k] for k in arrays):raise ValueError('Invalid salvaged worker arrays')
            for k in arrays:arrays[k][i]=saved[k]
        recovered+=1;valid=True
    if valid:done.add(i)
    else:raise ValueError('Successful worker record has no valid committed or temporary arrays')
initial=len(done);start=time.monotonic()
previous=json.loads((out/'resume_failed.json').read_text()) if (out/'resume_failed.json').exists() else json.loads((out/'failed.json').read_text())
first_elapsed=previous.get('total_seconds',previous.get('elapsed_seconds'))
attempt=1
while (report/('attempt'+str(attempt))).exists():attempt+=1
archive=report/('attempt'+str(attempt));archive.mkdir(exist_ok=False)
if (out/'resume_failed.json').exists():(out/'resume_failed.json').rename(out/('resume_failed_attempt'+str(attempt-1)+'.json'))
if (out/'resume_config.json').exists():(out/'resume_config.json').rename(out/('resume_config_attempt'+str(attempt-1)+'.json'))
regular=[i for i in range(len(ids)) if i not in done and counts[ids[i]]<=3_140_000]
oversized=[i for i in range(len(ids)) if i not in done and counts[ids[i]]>3_140_000]
print(json.dumps({'resumed_verified_rows':initial,'salvaged_rows':recovered,'regular':len(regular),'serial_oversized':len(oversized)}),flush=True)
provenance={'initial_verified':initial,'salvaged':recovered,'regular_workers':4,'regular_as_gib':2,'oversized_workers':1,'oversized_as_gib':4,'oversized_ids':[ids[i] for i in oversized],'source_sha256':{p:sha(p) for p in [__file__,'scripts/single19_topology_csr_benchmark.py','src/single19_topology.py','src/single19_topology_csr.py']}}
(out/'resume_config.json').write_text(json.dumps(provenance,indent=2))

def extract(i,limit):
    item=ids[i];p=report/(item+'.json');data=report/(item+'.npz')
    if p.exists():p.rename(archive/p.name)
    try:
        process=subprocess.run([sys.executable,'scripts/single19_topology_csr_benchmark.py','--worker','--item',item,'--mesh',str(index[item]),'--record',str(p),'--arrays',str(data),'--memory-gib',str(limit)],capture_output=True,text=True,timeout=60 if limit==2 else 120)
    except subprocess.TimeoutExpired:raise RuntimeError('worker_timeout:'+item) from None
    if not p.exists():raise RuntimeError('missing_worker_record:'+item)
    r=json.loads(p.read_text())
    if process.returncode or not r['ok']:raise RuntimeError('worker_failed:'+item+':'+r.get('error','exit'))
    return i,data

def commit(result):
    i,data=result
    with np.load(data,allow_pickle=False) as r:
        for k in arrays:arrays[k][i]=r[k]
    data.unlink();done.add(i)
    if len(done)%100==0:print(json.dumps({'done':len(done),'rows':len(ids),'total_extraction_seconds':first_elapsed+time.monotonic()-start}),flush=True)

def budget():
    if first_elapsed+time.monotonic()-start>=3600:raise TimeoutError('total_extraction_60min_budget')

try:
    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        pending={};position=0
        while position<len(regular) or pending:
            budget()
            while position<len(regular) and len(pending)<4:
                f=pool.submit(extract,regular[position],2);pending[f]=regular[position];position+=1
            ready,_=cf.wait(pending,timeout=10,return_when=cf.FIRST_COMPLETED)
            for f in ready:del pending[f];commit(f.result())
    print(json.dumps({'stage':'serial_oversized','rows':len(oversized)}),flush=True)
    for i in oversized:
        budget();commit(extract(i,4))
    for a in arrays.values():a.flush()
    if len(done)!=3074:raise RuntimeError('Incomplete rows')
    result={'complete':True,'rows':len(ids),'manifest':MANIFEST,'manifest_sha256':sha(MANIFEST),'elapsed_seconds':first_elapsed+time.monotonic()-start,'array_sha256':{k:sha(out/(k+'.npy')) for k in arrays},'ids_sha256':sha(out/'ids.json'),'no_missing_or_excluded_rows':True,'resume_config_sha256':sha(out/'resume_config.json')}
    (out/'complete.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
except Exception as e:
    (out/'resume_failed.json').write_text(json.dumps({'complete':False,'done':len(done),'error':type(e).__name__+':'+str(e),'total_seconds':first_elapsed+time.monotonic()-start},indent=2));raise
