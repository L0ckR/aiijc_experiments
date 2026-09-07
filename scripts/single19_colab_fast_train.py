"""Execute the unchanged bundled fine-tuner with exact HF weights.

Early mode is a gradient preflight on two fixed training rows, NOT a benchmark.
Full mode uses the original unmodified loaders and full split.
"""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.single19_colab_fast_core import BACKBONE,REVISION,select_subset

def main():
    mode=sys.argv[1]
    if mode not in ('early','full'):raise ValueError(mode)
    import torch,timm
    if not torch.cuda.is_available():raise RuntimeError('GPU required; never silently run CPU')
    from torch.utils.data import Subset
    from scripts import finetune_dinov2 as finetune
    create_model=timm.create_model
    def pinned(name,*args,**kwargs):
        if name!=BACKBONE:raise ValueError('Unexpected encoder')
        kwargs['pretrained_cfg_overlay']={'hf_hub_id':f'timm/{BACKBONE}@{REVISION}'}
        return create_model(name,*args,**kwargs)
    timm.create_model=pinned
    if mode=='early':
        ids,_=select_subset(Path.cwd());original=finetune.loader
        def subset_loader(dataset,batch_size,workers,shuffle=False,seed=42):
            if shuffle:
                if dataset.frame.item_id.iloc[:2].tolist()!=ids or len(dataset)!=5961:raise ValueError('Subset train order mismatch')
                dataset=Subset(dataset,[0,1])
            return original(dataset,batch_size,workers,shuffle,seed)
        finetune.loader=subset_loader
        print('EARLY_PREFLIGHT_NOT_BENCHMARK',json.dumps({'ids':ids,'revision':REVISION,'epochs':3,'steps_per_epoch':2}),flush=True)
    sys.argv=['finetune_dinov2','--data','data/AIC_data','--head','models_siglip2_so400m_bce/fold_0.pt','--backbone',BACKBONE,'--epochs','3','--unfreeze-blocks','4','--batch-size','1','--accumulation','8','--workers','2','--grad-scale','1024','--loss','metric','--normal-flip','--output','early_smoke' if mode=='early' else 'result']
    if mode=='early':sys.argv+=['--smoke-steps','2']
    finetune.main()

if __name__=='__main__':main()
