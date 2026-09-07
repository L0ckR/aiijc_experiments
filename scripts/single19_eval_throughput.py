"""Opt-in ordered evaluation for future trainers; never changes existing trainer."""
import time
import numpy as np
import torch
from torch.utils.data import DataLoader


def _worker_init(_):
    torch.set_num_threads(1)


def evaluation_loader(dataset,batch_size=1,workers=0,prefetch_factor=2,persistent_workers=False,pin_memory=False):
    if batch_size<1 or workers<0 or prefetch_factor<1:raise ValueError('Invalid evaluation loader budget')
    kwargs={}
    if workers:kwargs.update(prefetch_factor=prefetch_factor,persistent_workers=persistent_workers,worker_init_fn=_worker_init)
    return DataLoader(dataset,batch_size=batch_size,num_workers=workers,shuffle=False,drop_last=False,
                      pin_memory=pin_memory,**kwargs)


@torch.inference_mode()
def evaluate_ordered(model,data_loader,device,expected_ids,progress=None):
    """Return logits/probabilities in asserted ID order, including the final short batch.

    No precision, TTA, threshold or model changes. CPU transfer synchronizes each
    batch as in the existing infer. CUDA stages are end-to-end batch timings,
    not isolated GPU kernel timings; no synthetic GPU speedup claim.
    """
    expected=list(map(str,expected_ids))
    if not expected or len(set(expected))!=len(expected):raise ValueError('Expected IDs must be nonempty and unique')
    model.eval();logits=[];seen=[];wait=0.;compute=0.;start=time.perf_counter();iterator=iter(data_loader)
    while True:
        before=time.perf_counter()
        try:batch=next(iterator)
        except StopIteration:break
        wait+=time.perf_counter()-before
        batchids=list(map(str,batch['item_id']))
        if batchids!=expected[len(seen):len(seen)+len(batchids)]:raise ValueError('Evaluation ID order mismatch')
        before=time.perf_counter()
        result=model(batch['images'].to(device,non_blocking=True),batch['geometry'].to(device,non_blocking=True))
        if result.ndim!=2 or len(result)!=len(batchids):raise ValueError('Unexpected model output')
        value=result.float().cpu().numpy()
        if not np.isfinite(value).all():raise ValueError('Nonfinite evaluation logits')
        logits.append(value);seen.extend(batchids);compute+=time.perf_counter()-before
        if progress:progress({'rows':len(seen),'total':len(expected),'seconds':time.perf_counter()-start})
    if seen!=expected:raise ValueError('Incomplete evaluation coverage')
    value=np.concatenate(logits)
    # Torch sigmoid mirrors existing infer, avoiding precision changes.
    probabilities=torch.from_numpy(value).sigmoid().numpy()
    return {'logits':value,'probabilities':probabilities,'ids':seen,'timing':{'rows':len(seen),'wall_seconds':time.perf_counter()-start,'loader_wait_seconds':wait,'model_transfer_seconds':compute}}
