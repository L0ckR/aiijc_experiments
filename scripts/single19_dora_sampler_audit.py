"""Eight bounded raw train NPZ only, no weights or GPU. Explicit prototype, not official sampler."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='2'
import sys,json,csv,time,resource,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.single19_dora_sampling import sample_raw
from src.paths import build_file_index,resolve_split_dir

def main():
 out=Path('reports/single19_dora_sampler');out.mkdir(exist_ok=False);rows=json.load(open('reports/single19_topology_feasibility/results.json'))['records'];ids=[r['item_id'] for r in rows if r.get('ok') and 30<r.get('faces',0)<5000][:8]
 folds={r['item_id']:int(r['fold']) for r in csv.DictReader(open('models/folds.csv'))};assert len(ids)==8 and all(folds[i]==2 for i in ids)
 idx=build_file_index(resolve_split_dir(Path('data/AIC_data'),'train'),'.npz');start=time.monotonic();records=[]
 for item in ids:
  with np.load(idx[item],allow_pickle=False) as z:v=z['vertices'];f=z['faces']
  rawhash=hashlib.sha256(v.tobytes()+f.tobytes()).hexdigest();begin=time.monotonic();a,b,stats=sample_raw(v,f,item)
  np.random.seed(43);np.random.rand(31);again1,again2,_=sample_raw(v,f,item)
  assert np.array_equal(a,again1) and np.array_equal(b,again2);assert rawhash==hashlib.sha256(v.tobytes()+f.tobytes()).hexdigest()
  records.append({'item_id':item,'fold':2,'seconds_two_calls':time.monotonic()-begin,'source_sha256':hashlib.sha256(idx[item].read_bytes()).hexdigest(),'shape_each':list(a.shape),'output_bytes':a.nbytes+b.nbytes,'deterministic':True,'raw_arrays_unchanged':True,**stats})
 result={'verdict':'blocked_official_sampler_equivalence_unvalidated','processed':8,'train_fold':2,'normal_equivalence':False,'no_watertight_remesh':True,'GPU':False,'weights':False,'full_cache':False,'seconds':time.monotonic()-start,'peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'records':records,'source_sha256':{p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ['src/single19_dora_sampling.py','scripts/single19_dora_sampler_audit.py','tests/test_single19_dora_sampling.py']}}
 (out/'audit.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='records'},indent=2))
if __name__=='__main__':main()
