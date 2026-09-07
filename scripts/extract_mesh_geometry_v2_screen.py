"""Resumable explicit3074 geometry-v2 cache, two CPU workers, no labels."""
import argparse,json,sys,time,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.mesh_geometry_v2 import mesh_geometry_v2

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def worker(task):
    item,path,chunk,limit=task;started=time.monotonic()
    with np.load(path) as z:r=mesh_geometry_v2(z['vertices'],z['faces'],chunk_size=chunk,max_topology_faces=limit)
    return {'item_id':item,'features':{k:(float(v) if np.isfinite(v) else None) for k,v in r.items()},'seconds':time.monotonic()-started}
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);a=ap.parse_args();c=json.loads(Path(a.config).read_text());out=Path(c['output']);out.mkdir(parents=True,exist_ok=True);assert c['workers'] in (2,4)
    for p,h in c['source_sha256'].items():assert sha(p)==h,p
    pins={'runner':sha(__file__),'config':sha(a.config),**c['source_sha256']};pinfile=out/'input_hashes.json'
    if pinfile.exists():assert json.loads(pinfile.read_text())==pins
    else:pinfile.write_text(json.dumps(pins,indent=2)+'\n')
    assert not (out/'complete.json').exists()
    m=json.loads(Path(c['manifest']).read_text());ids=sum([m['parts'][part]['ids'] for part in c['parts']],[]);assert len(ids)==3074 and len(set(ids))==3074
    old={};journal=out/'rows.jsonl'
    if journal.exists():
        for line in journal.read_text().splitlines():
            row=json.loads(line);assert row['item_id'] not in old;old[row['item_id']]=row
    assert set(old)<=set(ids)
    index={p.stem:p for p in Path(c['mesh_root']).rglob('*.npz')};assert set(ids)<=set(index)
    tasks=[(item,index[item],c['chunk_size'],c['max_topology_faces']) for item in ids if item not in old];started=time.monotonic()
    with ProcessPoolExecutor(max_workers=c['workers']) as pool,journal.open('a') as log:
        for row in pool.map(worker,tasks,chunksize=1):
            old[row['item_id']]=row;log.write(json.dumps(row,allow_nan=False)+'\n');log.flush()
            if len(old)%32==0:print(json.dumps({'rows':len(old),'seconds':time.monotonic()-started}),flush=True)
    cols=sorted(set().union(*(row['features'].keys() for row in old.values())));x=np.array([[old[item]['features'].get(k) for k in cols] for item in ids],np.float64);assert not np.isinf(x).any()
    reference=np.load(c['resource_cache']);pos={item:i for i,item in enumerate(ids)}
    for i,item in enumerate(reference['item_id']):
        ref=reference['features'][i];cur=x[pos[str(item)],[cols.index(k) for k in reference['columns']]];assert np.array_equal(cur,ref,equal_nan=True)
    np.savez_compressed(out/'features.npz',item_id=np.array(ids),columns=np.array(cols),features=x)
    r={'status':'PASS','rows':3074,'labels_read':False,'known16_exact':True,'seconds_this_process':time.monotonic()-started,'features_sha256':sha(out/'features.npz'),'source_sha256':pins,'availability':'NaN marked unavailable; no sampled topology'};(out/'complete.json').write_text(json.dumps(r,indent=2)+'\n')
if __name__=='__main__':main()
