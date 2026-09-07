import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys,json,time,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd,torch
from torch.utils.data import Dataset
from src.frozen_view_head import FrozenViewHead
from src.tabular_pipeline import assemble,cleaned_geometry
from src.config import TARGET_COLUMNS
from src.metrics import competition_score
from scripts.single19_eval_throughput import evaluation_loader,evaluate_ordered

class Cached(Dataset):
    def __init__(self,x,g,ids):self.x=x;self.g=g;self.ids=ids
    def __len__(self):return len(self.ids)
    def __getitem__(self,i):return {'images':torch.from_numpy(self.x[i]),'geometry':torch.from_numpy(self.g[i]),'item_id':self.ids[i]}

def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    out=Path('reports/single19_eval_throughput');out.mkdir(exist_ok=False)
    guarded=[Path('scripts/finetune_dinov2.py'),Path('src/dino_stat_net.py')]
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    initial={str(p):digest(p) for p in guarded}
    saved=torch.load('models_siglip2_bce_fold1_v1/fold_1.pt',map_location='cpu',weights_only=False)
    labels=pd.read_csv('data/AIC_data/train.csv').set_index('item_id');folds=pd.read_csv('models/folds.csv');ids=folds.loc[folds.fold==1,'item_id'].tolist()[:33]
    frame,_,_=assemble(Path('data/AIC_data'),'train');frame=cleaned_geometry(frame).loc[ids,saved['stat_columns']]
    g=frame.replace([np.inf,-np.inf],np.nan).to_numpy(np.float32);g=np.where(np.isnan(g),saved['stat_median'],g).astype(np.float32);g=np.clip((g-saved['stat_mean'])/saved['stat_std'],-10,10)
    cache=Path(saved['cache']);positions=pd.Index(pd.read_csv(cache/'train_ids.csv').item_id).get_indexer(ids);assert (positions>=0).all()
    x=np.array(np.load(cache/'train.npy',mmap_mode='r')[positions],dtype=np.float32)
    model=FrozenViewHead(x.shape[-1],saved['geometry_dim']);model.load_state_dict(saved['model']);data=Cached(x,g,ids)
    reference=evaluate_ordered(model,evaluation_loader(data,1),torch.device('cpu'),ids);records=[]
    y=labels.loc[ids,TARGET_COLUMNS].to_numpy();thresholds=np.full(11,.5)
    for batch,workers in ((1,0),(8,0),(8,1)):
        result=evaluate_ordered(model,evaluation_loader(data,batch,workers),torch.device('cpu'),ids)
        delta=float(np.max(np.abs(reference['logits']-result['logits'])))
        assert np.allclose(reference['logits'],result['logits'],atol=3e-6,rtol=1e-5)
        assert np.array_equal(reference['probabilities']>=thresholds,result['probabilities']>=thresholds)
        records.append({'batch':batch,'workers':workers,'max_logit_error':delta,'metric':competition_score(y,result['probabilities']>=thresholds),'timing':result['timing']})
    # Real PNG decode/transform equivalence; no surrogate image-model logits.
    from src.data import MultiViewDataset
    from scripts.finetune_dinov2 import cache_transform
    from src.paths import build_file_index,resolve_split_dir
    rawframe=labels.loc[ids[:8]].reset_index();geometry=pd.DataFrame(g[:8],columns=saved['stat_columns']);geometry.insert(0,'item_id',ids[:8])
    png=MultiViewDataset(rawframe,build_file_index(resolve_split_dir(Path('data/AIC_data'),'train'),'.png'),geometry,384,False)
    png.transform=cache_transform(json.loads((cache/'config.json').read_text()))
    hashes=None;rawrecords=[]
    for batch,workers in ((1,0),(4,0),(4,1)):
        start=time.perf_counter();got=[];order=[]
        for b in evaluation_loader(png,batch,workers):
            got.extend(hashlib.sha256(row.numpy().tobytes()).hexdigest() for row in b['images']);order.extend(b['item_id'])
        if hashes is None:hashes=got
        assert hashes==got and order==ids[:8]
        rawrecords.append({'batch':batch,'workers':workers,'seconds':time.perf_counter()-start,'exact_image_tensor_hashes':True})
    assert initial=={str(p):digest(p) for p in guarded}
    report={'head_rows':33,'head_results':records,'real_png_rows':8,'real_png_results':rawrecords,'frozen_guarded_hashes':initial,'scope':'CPU actual saved SigLIP head on real cached descriptors plus actual PNG preprocessing. Full encoder/CUDA batching equivalence and speed not tested; must pass later opt-in GPU smoke before use.'}
    (out/'results.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
if __name__=='__main__':main()
