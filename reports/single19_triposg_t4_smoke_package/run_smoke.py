"""Prepared-only. Run only in a fresh T4 session: timeout 300s python run_smoke.py --execute."""
import argparse, hashlib, json, subprocess, sys, time
from pathlib import Path

ROOT=Path(__file__).resolve().parent; SHA='a2e667c24927a5a35e5f19fcb4c75890e9399aa966b6db8131d7df733a750c8b'
URL='https://huggingface.co/VAST-AI/TripoSG/resolve/2c1c516d22d58db486a058d98d31bb6177344e06/vae/diffusion_pytorch_model.safetensors'
def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 a=argparse.ArgumentParser();a.add_argument('--execute',action='store_true');x=a.parse_args()
 if not x.execute: print('PREPARED_NOT_DISPATCHED; requires fresh T4 and external timeout 300s'); return
 import torch
 if not torch.cuda.is_available() or 'T4' not in torch.cuda.get_device_name(0).upper(): raise RuntimeError('fresh T4 required')
 if torch.cuda.mem_get_info()[0] < 9*2**30: raise RuntimeError('need >=9GiB free')
 # Match the installed torch/CUDA ABI; fail if an official binary wheel cannot install.
 tag=torch.__version__.split('+')[0]; cuda='cu'+torch.version.cuda.replace('.','')
 subprocess.run([sys.executable,'-m','pip','install','--only-binary=:all:','--no-deps','torch-cluster==1.6.3','-f',f'https://data.pyg.org/whl/torch-{tag}+{cuda}.html'],check=True)
 subprocess.run([sys.executable,'-m','pip','install','diffusers==0.30.3','einops','safetensors'],check=True)
 from torch_cluster import fps
 p=torch.tensor([[0.,0,0],[1,0,0],[0,2,0],[0,0,0],[0,3,0],[0,0,4]],device='cuda'); b=torch.tensor([0,0,0,1,1,1],device='cuda')
 q=fps(p,b,ratio=.5,random_start=False)
 if q.numel()!=4 or not torch.equal(q[:2],torch.tensor([0,2],device='cuda')): raise RuntimeError('native FPS deterministic semantic gate failed')
 ck=ROOT/'diffusion_pytorch_model.safetensors'
 if not ck.exists(): subprocess.run(['curl','--fail','--location','--output',str(ck),URL],check=True)
 if ck.stat().st_size!=970685468 or digest(ck)!=SHA: raise RuntimeError('pinned VAE SHA/size failed')
 # The following strict subset is intentionally encoder+quant only; decoder/post_quant are excluded by design.
 from safetensors.torch import load_file
 state=load_file(str(ck),device='cpu'); sub={k:v for k,v in state.items() if k.startswith('encoder.') or k.startswith('quant.')}
 if len(sub)!=125: raise RuntimeError(f'expected 125 encoder+quant tensors, got {len(sub)}')
 from preprocess import sample_raw_surface
 import numpy as np
 with np.load(ROOT/'input_mesh.npz',allow_pickle=False) as m: raw,candidate,_=sample_raw_surface(m['vertices'],m['faces'],'triposg-smoke')
 from triposg.models.autoencoders.autoencoder_kl_triposg import TripoSGEncoder
 from triposg.models.embeddings import FrequencyPositionalEmbedding
 class EncoderQuant(torch.nn.Module):
  def __init__(self):
   super().__init__(); self.encoder=TripoSGEncoder(54,512,8,8); self.quant=torch.nn.Linear(512,128)
   self.embedder=FrequencyPositionalEmbedding(8,True,3,True,False)
  def forward(self, surface, queries):
   kv=torch.cat([self.embedder(surface[...,:3]),surface[...,3:]],-1); return self.quant(self.encoder(queries,kv))
 model=EncoderQuant().eval(); missing,unexpected=model.load_state_dict(sub,strict=True)
 if missing or unexpected: raise RuntimeError('strict encoder+quant load failed')
 surface=torch.from_numpy(raw).unsqueeze(0).cuda().half(); cand=torch.from_numpy(candidate).cuda(); batch=torch.zeros(8192,dtype=torch.long,device='cuda')
 queries=surface[:,cand][fps(surface[0,cand,:3].float(),batch,ratio=.25,random_start=False)].view(1,2048,6)
 with torch.no_grad(), torch.backends.cuda.sdp_kernel(enable_flash=True,enable_math=False,enable_mem_efficient=True):
  first=model.cuda().half()(surface,queries); torch.cuda.synchronize(); second=model(surface,queries); torch.cuda.synchronize()
 if first.shape != (1,2048,128) or not torch.isfinite(first).all() or not torch.equal(first,second): raise RuntimeError('shape/finite/repeat gate failed')
 (ROOT/'result.json').write_text(json.dumps({'shape':list(first.shape),'finite':True,'repeat_exact':True,'elapsed':time.monotonic()},indent=2))
if __name__=='__main__': main()
