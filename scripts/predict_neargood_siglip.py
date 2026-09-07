"""Replay checkpoint validation rows, then export the requested single-model submission."""
import json, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from scripts.infer_dino_fold12_test import geometry_for, sha
from scripts.finetune_dinov2 import cache_transform
from scripts.train import loader, infer, seed_everything
from src.dino_stat_net import DinoStatNet
from src.data import MultiViewDataset
from src.paths import build_file_index, resolve_split_dir
from src.tabular_pipeline import assemble
from src.config import TARGET_COLUMNS, SUBMISSION_COLUMNS
from src.metrics import enforce_quality_consistency

def main():
    out=Path('experiments/siglip/reports/20260907_neargood_submission_r01')
    if (out/'submission_siglip_neargood.csv').exists(): raise FileExistsError('Submission already exists')
    out.mkdir(parents=True,exist_ok=True)
    checkpoint=Path('experiments/siglip/models/20260907_neargood_fold2_r01/fold_2.pt')
    torch.set_num_threads(2); seed_everything(42)
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False,mmap=True)
    cache=json.loads((Path(saved['cache'])/'config.json').read_text())
    model=DinoStatNet(saved['geometry_dim'],image_size=saved['image_size'],pretrained=False,unfreeze_blocks=saved['unfreeze_blocks'],backbone=saved['backbone'],unfreeze_pool=saved.get('unfreeze_pool',False))
    if saved.get('no_geometry_layernorm',False): model.head.geometry[0]=torch.nn.Identity()
    model.load_state_dict(saved['model'],strict=True); model.requires_grad_(False); model.to('cuda').eval()
    root=Path('data/AIC_data')
    def predict(ids,split):
        stat,_,_=assemble(root,split)
        index=build_file_index(resolve_split_dir(root,split),'.png')
        ds=MultiViewDataset(pd.DataFrame({'item_id':ids}),index,geometry_for(stat,ids,saved),saved['image_size'],False)
        ds.transform=cache_transform(cache)
        return infer(model,loader(ds,1,2,False),torch.device('cuda'),tta=False)
    old=pd.read_csv(checkpoint.parent/'oof_epoch_1_fold_2.csv').set_index('item_id')
    held=old.index[np.linspace(0,len(old)-1,8,dtype=int)]
    replay=predict(held,'train'); error=float(np.abs(replay-old.loc[held,['p_'+c for c in TARGET_COLUMNS]].to_numpy()).max())
    assert error<1e-5, error
    print('HELD_REPLAY',error,flush=True)
    ids=sorted(build_file_index(resolve_split_dir(root,'test'),'.png'))
    p=predict(ids,'test'); assert p.shape==(len(ids),11) and np.isfinite(p).all()
    pd.DataFrame(p,index=pd.Index(ids,name='item_id'),columns=['p_'+c for c in TARGET_COLUMNS]).to_csv(out/'probabilities.csv')
    adjusted=enforce_quality_consistency(p,saved['quality_alpha'],saved['quality_rule'])
    binary=(adjusted>=np.asarray(saved['thresholds'])).astype(np.int8)
    submission=out/'submission_siglip_neargood.csv'
    pd.DataFrame(binary,index=pd.Index(ids,name='item_id'),columns=SUBMISSION_COLUMNS).to_csv(submission)
    result={'checkpoint':str(checkpoint),'checkpoint_sha256':sha(checkpoint),'submission_sha256':sha(submission),'rows':len(ids),'held_replay_max_error':error,'calibration':'saved fold2 quality rule and thresholds; no test fitting','quality_alpha':float(saved['quality_alpha']),'quality_rule':saved['quality_rule'],'thresholds':np.asarray(saved['thresholds']).tolist(),'training':'single fold2 model trained on folds0/1; not full refit'}
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print('COMPLETE',str(submission),flush=True)

if __name__=='__main__': main()
