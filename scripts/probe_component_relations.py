"""CPU full component resource16, with explicit overflow; no images/labels/GPU."""
import argparse,concurrent.futures,hashlib,json,resource,sys,time,traceback,runpy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.component_relations_geometry import decompose

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def one(item,c):
 start=time.monotonic();path=Path(c['mesh_root'])/(item+'.npz');assert sha(path)==c['input_sha256'][str(path)]
 with np.load(path,allow_pickle=False) as z:meta,arrays=decompose(z['vertices'],z['faces'],c['top_k'])
 out=Path(c['output'])/(item+'.npz');assert not out.exists();np.savez_compressed(out,item_id=np.asarray(item),**arrays);return {'item_id':item,**meta,'seconds':time.monotonic()-start,'peak_worker_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'artifact_sha256':sha(out),'artifact_bytes':out.stat().st_size}
def main(c):
 out=Path(c['output']);out.mkdir(exist_ok=True);assert not (out/'results.json').exists()
 for p,h in c['input_sha256'].items():assert sha(p)==h,p
 assert c['workers']==2 and c['top_k']==8 and len(c['sample_ids'])==16
 tests=runpy.run_path(c['tests']);names=[k for k in tests if k.startswith('test_')]
 for n in names:tests[n]()
 (out/'synthetic_results.json').write_text(json.dumps({'status':'passed','tests':names},indent=2)+'\n');records=[];start=time.monotonic()
 with concurrent.futures.ProcessPoolExecutor(max_workers=2) as pool:
  futures=[pool.submit(one,i,c) for i in c['sample_ids']]
  for future in concurrent.futures.as_completed(futures,timeout=c['deadline_seconds']):
   records.append(future.result());print(json.dumps(records[-1]),flush=True)
 lookup={r['item_id']:r for r in records};records=[lookup[i] for i in c['sample_ids']];r={'status':'completed','rows':16,'seconds':time.monotonic()-start,'labels_read':False,'gpu_used':False,'records':records,'peak_worker_rss_mib':max(x['peak_worker_rss_mib'] for x in records),'source_sha256':sha(__file__),'input_sha256':c['input_sha256']};(out/'results.json').write_text(json.dumps(r,indent=2)+'\n')
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);c=json.loads(Path(ap.parse_args().config).read_text())
 try:main(c)
 except BaseException as e:
  Path(c['output']).mkdir(exist_ok=True);(Path(c['output'])/'failure.json').write_text(json.dumps({'status':'failed','error':repr(e),'traceback':traceback.format_exc()},indent=2)+'\n');raise
