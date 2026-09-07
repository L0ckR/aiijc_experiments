"""Explicit future smoke launcher; never queues, stops or restarts other jobs."""
import argparse,hashlib,json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--execute-smoke',action='store_true');args=ap.parse_args();os.chdir(ROOT)
 protocol=json.loads(Path('reports/single19_patch_pool_protocol.json').read_text())
 if not args.execute_smoke:
  print('PREPARED ONLY; explicit --execute-smoke required');return
 for name,digest in protocol['source_sha256'].items():
  with Path(name).open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
  if actual!=digest:raise RuntimeError('Source/provenance drift: '+name)
 ref=Path.home()/'.cache/huggingface/hub/models--timm--vit_so400m_patch16_siglip_384.v2_webli/refs/main'
 if ref.read_text().strip()!=protocol['revision']:raise RuntimeError('Cached revision drift')
 output=Path(protocol['smoke_output'])
 if output.exists():raise FileExistsError('Fresh output required')
 available=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits','--id=0'],text=True,timeout=10).strip())*2**20
 if available<protocol['required_free_gib']*2**30:raise RuntimeError('Insufficient free GPU; no wait/retry/launch')
 with Path('reports/single19_patch_pool_smoke.claim').open('x') as f:f.write(str(os.getpid()))
 env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
 with Path('reports/single19_patch_pool_cuda_smoke.log').open('x') as log:
  result=subprocess.run(protocol['smoke_command'],env=env,stdout=log,stderr=subprocess.STDOUT)
 if result.returncode:raise RuntimeError('Smoke failed; inspect log, no automatic full run')
 audit=json.loads((output/'pool_smoke.json').read_text())
 if audit['peak_bytes']>protocol['allocator_cap_gib']*2**30 or max(audit['pool_parameter_updates'].values())<=0:raise RuntimeError('Smoke result invalid')
 print('SMOKE PASS; full run remains separately controlled',json.dumps(audit))
if __name__=='__main__':main()
