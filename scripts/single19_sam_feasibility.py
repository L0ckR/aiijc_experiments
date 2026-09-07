"""Bounded CPU SAM optimizer feasibility; not a validation/model-selection experiment."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys,time,json,copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd,torch
from src.frozen_view_head import FrozenViewHead

def sam_step(model,optimizer,closure,rho=.05):
    if rho<0 or not np.isfinite(rho):raise ValueError('Invalid rho')
    parameters=[p for p in model.parameters() if p.requires_grad]
    before_rng=torch.random.get_rng_state();optimizer.zero_grad(set_to_none=True)
    first=closure()
    if not torch.isfinite(first):raise FloatingPointError('Nonfinite first loss')
    first.backward();after_rng=torch.random.get_rng_state()
    gradients=[p.grad for p in parameters if p.grad is not None]
    if not gradients or not all(torch.isfinite(g).all() for g in gradients):raise FloatingPointError('Invalid gradient')
    norm=torch.linalg.vector_norm(torch.stack([g.norm(2) for g in gradients]))
    originals=[p.detach().clone() for p in parameters]
    try:
        with torch.no_grad():
            for p in parameters:
                if p.grad is not None:p.add_(p.grad,alpha=rho/(float(norm)+1e-12))
        optimizer.zero_grad(set_to_none=True);torch.random.set_rng_state(before_rng)
        second=closure()
        if not torch.isfinite(second):raise FloatingPointError('Nonfinite perturbed loss')
        second.backward()
        if not all(p.grad is None or torch.isfinite(p.grad).all() for p in parameters):raise FloatingPointError('Invalid perturbed gradient')
    finally:
        with torch.no_grad():
            for p,original in zip(parameters,originals):p.copy_(original)
        torch.random.set_rng_state(after_rng)
    torch.nn.utils.clip_grad_norm_(parameters,5);optimizer.step()
    return float(first.detach()),float(second.detach())

def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    manifest=json.loads(Path('reports/siglip_quality_rank_control/manifest.json').read_text());ids=manifest['parts']['train']['ids'][:64]
    cache=Path('data/siglip2_so400m384');positions=pd.Index(pd.read_csv(cache/'train_ids.csv').item_id).get_indexer(ids);x=torch.from_numpy(np.array(np.load(cache/'train.npy',mmap_mode='r')[positions],dtype=np.float32))
    labels=pd.read_csv('data/AIC_data/train.csv').set_index('item_id');from src.config import TARGET_COLUMNS
    y=torch.from_numpy(labels.loc[ids,TARGET_COLUMNS].to_numpy(np.float32));g=torch.zeros(64,6)
    # Optimization primitive feasibility only: real descriptors/labels, explicitly dummy geometry.
    torch.manual_seed(42);source=FrozenViewHead(2304,6);runs=[]
    for rho in (0.,.05):
        model=copy.deepcopy(source).train();optimizer=torch.optim.AdamW(model.parameters(),lr=5e-4,weight_decay=.01);torch.manual_seed(123);start=time.perf_counter();loss=[]
        for step in range(8):
            idx=slice((step%2)*32,(step%2+1)*32)
            loss.append(sam_step(model,optimizer,lambda:torch.nn.functional.binary_cross_entropy_with_logits(model(x[idx],g[idx]),y[idx]),rho))
        runs.append({'rho':rho,'steps':8,'seconds':time.perf_counter()-start,'first_second_losses':loss,'finite_parameters':all(bool(torch.isfinite(p).all()) for p in model.parameters())})
    report={'runs':runs,'real_train_rows':64,'calibration_screen_rows_used':0,'dummy_geometry':True,'GPU':False,'score_computed':False,'hypothesis':'SAM optimization of one head/encoder, no averaging/ensemble','full_gate_started':False}
    Path('reports/single19_sam_feasibility.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
if __name__=='__main__':main()
