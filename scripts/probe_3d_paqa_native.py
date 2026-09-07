"""Two fresh-process Native sparse-convolution resource gate; original weights unchanged."""
import argparse,json,subprocess,sys,time,traceback
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.probe_3d_paqa_runtime import load_model as official_load,seed_all,infer_one,sha

def load_model(cfg):
 import spconv.pytorch as spconv
 import spconv.constants as constants
 from spconv.core import ConvAlgo
 assert constants.ALL_WEIGHT_IS_KRSC
 torch.backends.cuda.matmul.allow_tf32=False
 torch.backends.cudnn.allow_tf32=False
 constants.SPCONV_ALLOW_TF32=False
 model=official_load(cfg)
 count=0
 for m in model.modules():
  if isinstance(m,spconv.SubMConv3d):
   m.algo=ConvAlgo.Native;m.fp32_accum=True;count+=1
 assert count>0
 model.native_layer_count=count
 return model

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--child');a=ap.parse_args();cfg=json.loads(Path(a.config).read_text());out=Path(cfg['output']);out.mkdir(parents=True,exist_ok=True)
 if a.child:
  import scripts.audit_paqa_crossprocess as audit
  audit.load_model=load_model
  began=time.monotonic();torch.cuda.reset_peak_memory_stats();audit.child(cfg,a.child,'two')
  p=out/(a.child+'.json');r=json.loads(p.read_text());r.update(seconds=time.monotonic()-began,peak_bytes=torch.cuda.max_memory_allocated());p.write_text(json.dumps(r,indent=2)+'\n');return
 began=time.monotonic()
 for name in ['native_a','native_b']:
  with (out/(name+'.log')).open('w') as log:subprocess.run([sys.executable,__file__,'--config',a.config,'--child',name],stdout=log,stderr=subprocess.STDOUT,check=True)
 arrays=[np.load(out/(n+'.npz')) for n in ['native_a','native_b']];meta=[json.loads((out/(n+'.json')).read_text()) for n in ['native_a','native_b']]
 exact=all(x['input_hashes']==y['input_hashes'] for x,y in zip(meta[0]['rows'],meta[1]['rows']))
 assert arrays[0]['item_id'].tolist()==arrays[1]['item_id'].tolist()==cfg['sample_ids']
 deltas={k:float(abs(arrays[0][k]-arrays[1][k]).max()) for k in ['embedding','scores']}
 within=max(v for m in meta for row in m['rows'] for v in row['repeat'].values())
 passed=exact and max(deltas.values())<=cfg['repeat_atol'] and within<=cfg['repeat_atol'] and max(m['peak_bytes'] for m in meta)<10*2**30
 r={'status':'PASS' if passed else 'failed','labels_read':False,'rows':16,'input_hashes_crossprocess_exact':exact,'crossprocess_max_abs':deltas,'withinprocess_max_abs':within,'seconds':time.monotonic()-began,'processes':[{k:m[k] for k in ['seconds','peak_bytes','flags']} for m in meta],'source_sha256':sha(__file__),'config_sha256':sha(a.config),'dependency_sha256':{p:sha(p) for p in ['scripts/probe_3d_paqa_runtime.py','scripts/audit_paqa_crossprocess.py','src/paqa_features.py']}}
 (out/'results.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r),flush=True)
 if passed:np.savez_compressed(out/'smoke_outputs.npz',**{k:arrays[0][k] for k in arrays[0].files})
 else:raise RuntimeError('Native cross-process gate failed; see preserved results.json')
if __name__=='__main__':
 try:main()
 except Exception as exc:
  if '--config' in sys.argv:
   cfg=json.loads(Path(sys.argv[sys.argv.index('--config')+1]).read_text());out=Path(cfg['output']);out.mkdir(parents=True,exist_ok=True);(out/'failure.json').write_text(json.dumps({'status':'failed','error':str(exc),'source_sha256':sha(__file__)},indent=2)+'\n')
  traceback.print_exc();sys.exit(1)
