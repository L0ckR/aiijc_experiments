import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import sys,json,time,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pandas as pd,torch
from safetensors.torch import load_file
ROOT=Path.cwd();OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'experiments/baseline_and_other/reports/20260907_new_signal_research_r01'))
from fast_voxel import voxelize
from src.single19_trellis_isolated.encoder import SparseStructureEncoder

def prepare(item):
 t=time.perf_counter()
 with np.load(ROOT/'data/AIC_data/train'/f'{item}.npz') as d:occ,covered=voxelize(d['vertices'],d['faces']);nf=len(d['faces'])
 return occ,{'id':item,'faces':nf,'covered':covered,'occupied':int(occ.sum()),'preprocess_seconds':time.perf_counter()-t}

def main():
 t=time.perf_counter();torch.set_num_threads(2)
 manifest_path=ROOT/'reports/siglip_quality_rank_control/manifest.json';manifest=json.loads(manifest_path.read_text());ids=sum([manifest['parts'][p]['ids'] for p in ['train','calibration','screen']],[])
 assert len(ids)==3074 and len(set(ids))==len(ids)
 output=ROOT/'data/trellis_latent_screen_r01';output.mkdir(exist_ok=False)
 pd.DataFrame({'item_id':ids}).to_csv(output/'ids.csv',index=False)
 latent=np.lib.format.open_memmap(output/'latent.npy',mode='w+',dtype='float16',shape=(len(ids),8,16,16,16))
 pooled=np.lib.format.open_memmap(output/'pooled.npy',mode='w+',dtype='float32',shape=(len(ids),536))
 ckpt=ROOT/'data/pretrained/trellis/ss_enc_conv3d_16l8_fp16.safetensors';assert hashlib.sha256(ckpt.read_bytes()).hexdigest()=='107874eeaa0feb82f51b19db5da7db534fb7e7f19e5a122b9ff1bc2e258bfc6d'
 model=SparseStructureEncoder(1,8,2,[32,128,512],num_res_blocks_middle=2,use_fp16=True).eval();state=load_file(str(ckpt));assert len(state)==74;model.load_state_dict(state,strict=True);model=model.cuda();model.requires_grad_(False)
 rows=[]
 with ThreadPoolExecutor(max_workers=4) as executor,torch.inference_mode():
  # Chunked producer limits pending occupancy/mesh memory.
  for start in range(0,len(ids),32):
   for i,(occ,meta) in enumerate(executor.map(prepare,ids[start:start+32]),start):
    x=torch.from_numpy(occ[None,None].astype('float32')).cuda();z=model(x,sample_posterior=False)
    assert torch.isfinite(z).all()
    latent[i]=z[0].cpu().numpy().astype('float16');flat=z.flatten(2)
    pooled[i]=torch.cat([torch.nn.functional.avg_pool3d(z,4).flatten(1),flat.mean(2),flat.amax(2),flat.std(2)],1)[0].cpu().numpy()
    rows.append(meta)
   if start%128==0:print(json.dumps({'rows':len(rows),'seconds':time.perf_counter()-t}),flush=True)
 latent.flush();pooled.flush()
 result={'rows':len(rows),'seconds':time.perf_counter()-t,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'finite':True,'no_labels_used':True,'manifest':str(manifest_path.relative_to(ROOT)),'cache':str(output.relative_to(ROOT)),'latent_shape':list(latent.shape),'pooled_shape':list(pooled.shape),'records':rows}
 (OUT/'results.json').write_text(json.dumps(result,indent=2)+'\n');(output/'complete.json').write_text(json.dumps({k:v for k,v in result.items() if k!='records'},indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='records'}))
if __name__=='__main__':main()
