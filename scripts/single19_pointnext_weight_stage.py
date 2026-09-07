"""Explicit pinned18.2MB public weight download only; no model dispatch."""
import json,hashlib,os
from pathlib import Path
import requests
ROOT=Path(__file__).resolve().parents[1]
def main():
 c=json.loads((ROOT/'reports/single19_pointnext_candidate.json').read_text());out=ROOT/'data/pretrained/pointnext_sm_c64';out.mkdir(parents=True,exist_ok=True);p=out/'model.safetensors';temp=out/'model.safetensors.partial'
 def verify(p):return p.stat().st_size==c['weight_bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==c['weight_sha256']
 if p.exists():
  if not verify(p):raise ValueError('Existing weights differ; never overwrite')
 else:
  try:
   url='https://huggingface.co/'+c['model_id']+'/resolve/'+c['revision']+'/'+c['weight_file']
   with requests.get(url,stream=True,timeout=(10,45)) as response:
    response.raise_for_status();total=0
    with temp.open('xb') as f:
     for chunk in response.iter_content(1024*1024):
      total+=len(chunk)
      if total>c['weight_bytes']:raise ValueError('Weight download exceeded pinned size')
      f.write(chunk)
     f.flush();os.fsync(f.fileno())
   if not verify(temp):raise ValueError('Pinned weight size/SHA mismatch')
   temp.replace(p);p.chmod(0o444)
  finally:
   if temp.exists():temp.unlink()
 print(json.dumps({'path':str(p),'sha256':c['weight_sha256'],'bytes':p.stat().st_size,'gpu':False}))
if __name__=='__main__':main()
