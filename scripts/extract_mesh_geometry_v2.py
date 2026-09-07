"""Explicit fresh-cache geometry-v2 entrypoint; never overwrites legacy features."""
import argparse,json,sys,time,hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.mesh_geometry_v2 import mesh_geometry_v2

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);a=ap.parse_args();c=json.loads(Path(a.config).read_text());out=Path(c['output']);out.mkdir(parents=True,exist_ok=True)
    if (out/'features.npz').exists() or (out/'results.json').exists():raise FileExistsError('Fresh v2 cache required')
    assert c['cache_version']=='mesh_geometry_v2'
    for p,h in c['source_sha256'].items():assert sha(p)==h,p
    manifest=json.loads(Path(c['manifest']).read_text());ids=manifest['parts']['train']['ids'][:c['rows']];assert len(ids)==c['rows'] and len(set(ids))==len(ids)
    index={p.stem:p for p in Path(c['mesh_root']).rglob('*.npz')};assert set(ids)<=set(index)
    rows=[];timing=[];started=time.monotonic()
    for item in ids:
        before=time.monotonic()
        with np.load(index[item]) as d:r=mesh_geometry_v2(d['vertices'],d['faces'],chunk_size=c['chunk_size'],max_topology_faces=c['max_topology_faces'])
        rows.append(r);timing.append({'item_id':item,'seconds':time.monotonic()-before,'mesh_sha256':sha(index[item]),'input_faces':r['geom2_input_faces'],'topology_available':r['geom2_topology_available']});print(json.dumps(timing[-1]),flush=True)
    columns=sorted(set().union(*(r.keys() for r in rows)));x=np.array([[r.get(k,np.nan) for k in columns] for r in rows],np.float64);assert not np.isinf(x).any()
    np.savez_compressed(out/'features.npz',item_id=np.asarray(ids),columns=np.asarray(columns),features=x)
    result={'status':'completed','cache_version':c['cache_version'],'rows':len(ids),'columns':columns,'labels_read':False,'metric':None,'seconds':time.monotonic()-started,'measurements':timing,'features_sha256':sha(out/'features.npz'),'runner_sha256':sha(__file__),'config_sha256':sha(a.config),'source_sha256':c['source_sha256'],'missing_values':'NaN denotes unavailable; use geom2 availability flags. No sampled topology.'};(out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
