"""Conditional compact-only extraction: four single-thread CPU workers, 60min cap."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import concurrent.futures as cf
import hashlib,json,subprocess,sys,time,zipfile
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.paths import build_file_index,resolve_split_dir

MANIFEST='reports/siglip_quality_rank_control/manifest.json'

def sha(p):
    with Path(p).open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()

def validate_parts():
    paths=[MANIFEST,'reports/single19_metric_rank_control/manifest.json','reports/single19_visual_geo_gate/manifest.json']
    parts=[json.loads(Path(p).read_text())['parts'] for p in paths]
    keys=['train','calibration','screen'];ids=[]
    folds={r['item_id']:int(r['fold']) for r in __import__('csv').DictReader(open('models/folds.csv'))}
    for key,n in zip(keys,[1553,500,1021]):
        group=parts[0][key]['ids']
        if len(group)!=n or any(p[key]['ids']!=group for p in parts[1:]):raise ValueError('manifest_ids_mismatch')
        if any(folds[i]!=(2 if key=='train' else 1) for i in group):raise ValueError('fold_isolation_failure')
        ids+=group
    if len(ids)!=len(set(ids)):raise ValueError('overlapping_parts')
    return ids

def main():
    feasibility=json.loads(Path('reports/single19_topology_csr_retry/results.json').read_text())
    if feasibility['passed']!=128 or feasibility['four_worker_compact_estimated_minutes']>=30:raise RuntimeError('feasibility_not_passed')
    ids=validate_parts();index=build_file_index(resolve_split_dir(Path('data/AIC_data'),'train'),'.npz')
    if any(i not in index for i in ids):raise ValueError('missing_mesh')
    # Header-only preflight checks all mesh sizes before creating an incomplete cache.
    sizes=[]
    for item in ids:
        with zipfile.ZipFile(index[item]) as archive:
            with archive.open('faces.npy') as stream:
                version=np.lib.format.read_magic(stream)
                if version not in ((1,0),(2,0)):raise ValueError('unsupported_npy_header_version')
                reader=np.lib.format.read_array_header_1_0 if version==(1,0) else np.lib.format.read_array_header_2_0
                shape,_,_=reader(stream)
                if len(shape)!=2 or shape[1]!=3 or shape[0]>20_000_000:raise ValueError('unsupported_mesh_header')
                sizes.append(shape[0])
    out=Path('data/single19_topology_compact');out.mkdir(exist_ok=False)
    report=Path('reports/single19_topology_compact');report.mkdir(exist_ok=False)
    (out/'ids.json').write_text(json.dumps(ids))
    config={'manifest':MANIFEST,'manifest_sha256':sha(MANIFEST),'rows':len(ids),'patches':32,'width':64,'seed':42,'vertex_welding':False,'topology':'stored NPZ shared-index edges','features':['center_x','center_y','center_z','normal_x','normal_y','normal_z','log1p_doublearea_extent2','boundary_edges','nonmanifold_edges','degenerate'],'workers':4,'threads_per_worker':1,'worker_address_space_gib':2,'worker_timeout_seconds':60,'overall_timeout_seconds':3600,'max_faces_from_headers':max(sizes),'source_sha256':{p:sha(p) for p in ['src/single19_topology.py','src/single19_topology_csr.py','scripts/single19_topology_csr_benchmark.py',__file__]}}
    (out/'config.json').write_text(json.dumps(config,indent=2))
    specs={'features':((len(ids),32,64,10),'float32'),'mask':((len(ids),32,64),'bool'),'adjacency':((len(ids),32,64,64),'bool'),'face_ids':((len(ids),32,64),'int32')}
    arrays={k:np.lib.format.open_memmap(out/(k+'.npy'),mode='w+',dtype=dtype,shape=shape) for k,(shape,dtype) in specs.items()}
    start=time.monotonic();done=0
    def extract(i):
        item=ids[i];record=report/(item+'.json');data=report/(item+'.npz')
        p=subprocess.run([sys.executable,'scripts/single19_topology_csr_benchmark.py','--worker','--item',item,'--mesh',str(index[item]),'--record',str(record),'--arrays',str(data)],capture_output=True,text=True,timeout=60)
        if not record.exists():raise RuntimeError('missing_worker_result:'+item)
        r=json.loads(record.read_text())
        if p.returncode or not r['ok']:raise RuntimeError('worker_failed:'+item+':'+r.get('error','exit'))
        return i,data
    pending={};position=0
    try:
        with cf.ThreadPoolExecutor(max_workers=4) as pool:
            while done<len(ids):
                if time.monotonic()-start>=3600:raise TimeoutError('compact_extraction_60min_budget')
                while position<len(ids) and len(pending)<4:
                    future=pool.submit(extract,position);pending[future]=position;position+=1
                ready,_=cf.wait(pending,timeout=10,return_when=cf.FIRST_COMPLETED)
                for future in ready:
                    del pending[future];i,data=future.result()
                    with np.load(data,allow_pickle=False) as r:
                        for key in arrays:arrays[key][i]=r[key]
                    data.unlink();done+=1
                    if done%100==0:print(json.dumps({'done':done,'rows':len(ids),'elapsed':time.monotonic()-start}),flush=True)
        for array in arrays.values():array.flush()
        result={'complete':True,'rows':len(ids),'manifest':MANIFEST,'manifest_sha256':sha(MANIFEST),'elapsed_seconds':time.monotonic()-start,'array_sha256':{key:sha(out/(key+'.npy')) for key in arrays},'ids_sha256':sha(out/'ids.json'),'no_missing_or_excluded_rows':True}
        (out/'complete.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
    except Exception as error:
        (out/'failed.json').write_text(json.dumps({'complete':False,'done':done,'error':type(error).__name__+':'+str(error),'elapsed_seconds':time.monotonic()-start},indent=2));raise

if __name__=='__main__':main()
