"""Inert default CPU launcher; bounded own child only, no GPU or cloud calls."""
import argparse,hashlib,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sha(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--execute',action='store_true');args=ap.parse_args();os.chdir(ROOT)
 if not args.execute:print('PREPARED_CPU_ONLY; explicit dispatch and exact independent review required');return
 config=json.loads(Path('reports/single19_sam_protocol.json').read_text());review=json.loads(Path('reports/single19_sam_independent_review.json').read_text())
 if review.get('status')!='pass' or review.get('package_manifest_sha256')!=config['package_manifest_sha256']:raise ValueError('Exact package review required')
 for name,h in config['source_sha256'].items():
  if sha(name)!=h:raise ValueError('Source drift')
 if sha(Path(config['package'])/'manifest.json')!=config['package_manifest_sha256']:raise ValueError('Package drift')
 if Path(config['output']).exists():raise FileExistsError('Fresh output required')
 with Path('reports/single19_sam_launch.claim').open('x') as f:f.write(str(os.getpid()))
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
 command=[sys.executable,'-u',str(Path(config['package'])/'scripts/single19_sam_gate.py'),'run','--package',config['package'],'--output',config['output']]
 with Path('reports/single19_sam_gate.log').open('x') as log:
  child=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT)
  try:code=child.wait(timeout=900)
  except subprocess.TimeoutExpired:
   child.terminate()
   try:child.wait(timeout=10)
   except subprocess.TimeoutExpired:child.kill();child.wait()
   raise TimeoutError('Own CPU child exceeded15minutes; no automatic retry')
 if code:raise RuntimeError('Gate failed; no automatic retry')
 if json.loads((Path(config['output'])/'status.json').read_text()).get('stage')!='complete':raise RuntimeError('No authoritative completion')
 print('SAM_CPU_GATE_COMPLETE')
if __name__=='__main__':main()
