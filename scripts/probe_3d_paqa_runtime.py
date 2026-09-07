"""Strict official 3D-PAQA runtime and deterministic sixteen-object resource gate."""
import argparse,hashlib,json,random,sys,time,traceback
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load_file

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load_model(cfg):
 sys.path.insert(0,cfg['upstream_path'])
 from qt.models import PointTransformerV3
 assert sha(cfg['checkpoint_path'])=='da6f1f24d63ccf2c80a1afee4b640a2f234494bae670ac9bb0c125d7f6363222'
 assert sha(cfg['head_config_path'])=='f0081549aed53179cd927d222ba06cf6abca3f354459c1d19847a8ecef8e8e4f'
 args=json.loads(Path(cfg['head_config_path']).read_text())['model_args'];assert args['enable_flash'] and not args['multi_scale']
 model=PointTransformerV3(**args);model.load_state_dict(load_file(cfg['checkpoint_path']),strict=True);model.eval();model.requires_grad_(False)
 return model.to(cfg['device'])
def seed_all(seed):random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
def infer_one(model,data):
 count=len(data['coord']);batch={k:torch.from_numpy(np.asarray(data[k])).cuda() for k in ['coord','grid_coord','feat']};batch['offset']=torch.tensor([count],device='cuda',dtype=torch.long);captured=[]
 hook=model.cls_head.register_forward_pre_hook(lambda _m,args:captured.append(args[0].detach()))
 try:
  with torch.inference_mode():scores=model(batch)
 finally:hook.remove()
 embedding=captured[0];assert scores.shape==(1,6) and embedding.shape==(1,512);assert torch.isfinite(scores).all() and torch.isfinite(embedding).all()
 return embedding.float().cpu().numpy()[0],scores.float().cpu().numpy()[0]
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--load-only',action='store_true');a=ap.parse_args();cfg=json.loads(Path(a.config).read_text());out=Path(cfg['output']);out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);start=time.monotonic();seed_all(cfg['seed']);model=load_model(cfg)
 if a.load_only:print(json.dumps({'strict_load':'PASS','parameters':sum(x.numel() for x in model.parameters())}));return
 sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
 from src.paqa_features import prepare_paqa_input
 ids=cfg['sample_ids'];assert len(ids)==16 and len(set(ids))==16
 root=Path(cfg['mesh_root']);index={p.stem:p for p in root.rglob('*.npz')};assert set(ids)<=set(index)
 embeddings=[];scores=[];measurements=[];torch.cuda.reset_peak_memory_stats()
 for item in ids:
  began=time.monotonic();prepared=prepare_paqa_input(index[item],item,n_points=cfg['sample_points'],base_seed=cfg['seed']);data={'coord':prepared.coord,'grid_coord':prepared.grid_coord,'feat':prepared.feat}
  seed_all(cfg['seed']);e,p=infer_one(model,data);seed_all(cfg['seed']);e2,p2=infer_one(model,data);err=max(float(abs(e-e2).max()),float(abs(p-p2).max()));assert err<=cfg['repeat_atol'],err
  embeddings.append(e);scores.append(p);measurements.append({'item_id':item,'voxel_points':len(data['coord']),'repeat_max_abs':err,'repeat_exact':err==0,'seconds':time.monotonic()-began});print(json.dumps(measurements[-1]),flush=True)
 assert torch.cuda.max_memory_allocated()<10*2**30
 np.savez_compressed(out/'smoke_outputs.npz',item_id=np.asarray(ids),embedding=np.asarray(embeddings),scores=np.asarray(scores))
 result={'status':'PASS','strict_load':True,'rows':16,'labels_read':False,'seconds':time.monotonic()-start,'peak_bytes':torch.cuda.max_memory_allocated(),'measurements':measurements,'source_sha256':sha(__file__),'config_sha256':sha(a.config),'checkpoint_sha256':sha(cfg['checkpoint_path'])};(out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if __name__=='__main__':
 try:main()
 except Exception as exc:
  if '--config' in sys.argv:
   cfg=json.loads(Path(sys.argv[sys.argv.index('--config')+1]).read_text());out=Path(cfg['output']);out.mkdir(parents=True,exist_ok=True);(out/'failure.json').write_text(json.dumps({'status':'failed','error_type':type(exc).__name__,'error':str(exc),'source_sha256':sha(__file__)},indent=2)+'\n')
  traceback.print_exc();sys.exit(1)
