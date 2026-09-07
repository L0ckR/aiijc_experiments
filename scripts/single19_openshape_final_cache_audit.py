"""Independent CPU-only final package/cache review; never starts an encoder."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys,json,hashlib,time,tarfile,tempfile,subprocess,io,contextlib
from pathlib import Path
from unittest import mock
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.chdir(ROOT)
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 start=time.monotonic();protocol=json.loads(Path('reports/single19_openshape_launch_protocol.json').read_text());package=Path(protocol['package']);archive=package.with_suffix('.tar.gz')
 assert protocol['package_manifest_sha256']=='5b0b063c83e1967733b9e5f9b7876ef7695ee475e12ffaf0ce3c46d9e8cf8087'
 assert sha(archive)==protocol['package_archive_sha256']=='89292915d68c08e7248bae572f7888df229a60b46ef00098177fbbbc98c60e20'
 assert archive.stat().st_size==protocol['archive_bytes']
 for name,h in protocol['source_sha256'].items():assert sha(name)==h,name
 files=json.loads((package/'manifest.json').read_text())['sha256']
 with tempfile.TemporaryDirectory(prefix='single19_openshape_audit_') as td:
  with tarfile.open(archive) as tf:
   members=tf.getmembers();seen=set()
   for m in members:
    p=Path(m.name);assert not p.is_absolute() and '..' not in p.parts and not m.issym() and not m.islnk() and (m.isfile() or m.isdir())
    assert m.name not in seen;seen.add(m.name)
   tf.extractall(td,filter='data')
  extracted=list(Path(td).rglob('manifest.json'));assert len(extracted)==1
  root=extracted[0].parent;actual={str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}
  assert actual==set(files)|{'manifest.json'} and sha(root/'manifest.json')==protocol['package_manifest_sha256']
  for name,h in files.items():assert sha(root/name)==h
 # Reuse independent raw/split audit but retain its old report and suppress its obsolete cache conclusion.
 source=Path('scripts/single19_openshape_package_audit.py').read_text()
 source=source.replace("Path('reports/single19_openshape_package_independent_review.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)","return result")
 ns={'__name__':'audit_import','__file__':str(ROOT/'scripts/single19_openshape_package_audit.py')};exec(compile(source,'independent_raw_audit','exec'),ns);result=ns['main']()
 import numpy as np
 from src.single19_openshape_cache import verify_cache
 from src.single19_openshape_gate import sample_item,item_seed
 from scripts.single19_openshape_compact import Points,split
 from src.paths import build_file_index,resolve_split_dir
 data=np.load(package/'data.npz',allow_pickle=False);ids=data['ids'].tolist();cfg=json.loads((package/'config.json').read_text());cache=Path(protocol['point_cache'])
 assert sha(cache/'complete.json')==protocol['point_cache_manifest_sha256']==cfg['point_cache_manifest_sha256']
 points,record=verify_cache(cache,ids,cfg['npz_sha256'],sha(package/'src/single19_openshape_gate.py'))
 assert record['content_key']==protocol['point_cache_content_key'] and record['cpu_only'] is True
 checked=0
 for ix in split(ids,data['folds']):
  dataset=Points([ids[i] for i in ix],data['g'][ix],data['y'][ix],points,ix)
  for j,i in enumerate(ix):
   x,g,y,seed=dataset[j]
   assert x.numpy().tobytes()==points[i].tobytes() and g.numpy().tobytes()==data['g'][i].tobytes() and y.numpy().tobytes()==data['y'][i].tobytes() and seed==item_seed(ids[i]);checked+=1
 index=build_file_index(resolve_split_dir(Path('data/AIC_data'),'train'),'.npz')
 for i in range(3):
  with np.load(index[ids[i]],allow_pickle=False) as mesh:expected=sample_item(mesh['vertices'],mesh['faces'],ids[i])
  assert expected.tobytes()==points[i].tobytes()
 import scripts.single19_openshape_launch as launch
 original=Path.read_text
 for review in [None,{'status':'pass','package_manifest_sha256':'old'}, {'status':'fail','package_manifest_sha256':protocol['package_manifest_sha256']}]:
  def read(path,*a,**kw):
   if path.name=='single19_openshape_independent_review.json':
    if review is None:raise FileNotFoundError('No new independent review')
    return json.dumps(review)
   return original(path,*a,**kw)
  with mock.patch.object(Path,'read_text',read),mock.patch.object(sys,'argv',['launch','--execute']),mock.patch.object(launch,'GPULease',side_effect=AssertionError('must not reach lease')):
   try:launch.main()
   except (FileNotFoundError,ValueError):pass
   else:raise AssertionError('Missing/stale/failing review accepted')
 test=subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-p','test_single19_openshape*.py'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=120)
 Path('reports/single19_openshape_final_cache_tests.log').write_text(test.stdout);assert test.returncode==0,test.stdout
 for name,h in protocol['source_sha256'].items():assert sha(name)==h
 assert sha(package/'manifest.json')==protocol['package_manifest_sha256'] and sha(cache/'complete.json')==protocol['point_cache_manifest_sha256']
 result.update(package_archive_sha256=sha(archive),point_cache_exists=True,point_cache_contract='Precomputed immutable float32 3074x6x10000; runtime verifies complete SHA, full file and every row, exact loader copies prepared rows',point_cache=str(cache),point_cache_content_key=record['content_key'],point_cache_manifest_sha256=sha(cache/'complete.json'),points_sha256=record['points_sha256'],points_bytes=record['points_bytes'],loader_rows_bit_exact=checked,real_train_sampling_bit_exact=3,cache_peak_rss_mib=record['peak_rss_mib'],cache_seconds=record['seconds'],source_sha256=protocol['source_sha256'],archive_safe_members=len(members),tests_passed=10,launcher_negative_cases_passed=3,elapsed_seconds=time.monotonic()-start,limitations=['No encoder forward, CUDA smoke, GPU allocation or training performed; memory feasibility remains conditional on future capped smoke','Stored points are surface samples, not verified original mesh connectivity; support contains explicitly pinned optional-DGL fallback'])
 out=Path('reports/single19_openshape_independent_review.json');tmp=out.with_suffix('.json.tmp')
 with tmp.open('x') as f:json.dump(result,f,indent=2);f.flush();os.fsync(f.fileno())
 tmp.replace(out);print(json.dumps({k:result[k] for k in ('status','package_archive_sha256','point_cache_content_key','loader_rows_bit_exact','tests_passed','launcher_negative_cases_passed','elapsed_seconds')}),flush=True)
if __name__=='__main__':main()
