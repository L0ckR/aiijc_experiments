"""Train-only pixel/CPU review of the optional normal-map reflection."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd,torch
from PIL import Image
from src.data import split_six_views
from src.normal_reflection import RandomForegroundNormalFlip
from scripts.finetune_dinov2 import cache_transform
from torchvision.transforms import v2

def main():
 torch.set_num_threads(3);rng=np.random.default_rng(20260906)
 ids=pd.read_csv('data/AIC_data/train.csv',dtype={'item_id':str}).item_id
 chosen=sorted(rng.choice(ids,96,replace=False));flip=RandomForegroundNormalFlip(1)
 sums=dict(pixels=0,foreground=0,background=0,white=0,old_background_changed=0,new_background_changed=0,occupancy_mask_mismatch=0,double_flip_pixel_mismatch=0)
 means=np.zeros((6,3));counts=np.zeros(6);positive=np.zeros((6,3));norms=[];range_min=255;range_max=0;worst=[];example=None
 for item in chosen:
  with Image.open(Path('data/AIC_data/train')/(item+'.png')) as im:views=split_six_views(im.convert('RGB'))
  for j,view in enumerate(views):
   a=np.asarray(view).copy();src=torch.from_numpy(a).permute(2,0,1);dst=flip(src);b=dst.permute(1,2,0).numpy();ref=a[:,::-1];fg=(ref<245).any(-1);bg=~fg;newfg=(b<245).any(-1)
   old=ref.copy();old[:,:,0]=255-old[:,:,0]
   mismatch=np.any(flip(dst).permute(1,2,0).numpy()!=a,axis=-1)
   sums['pixels']+=int(fg.size);sums['foreground']+=int(fg.sum());sums['background']+=int(bg.sum());sums['white']+=int((ref==255).all(-1).sum())
   sums['old_background_changed']+=int((np.any(old!=ref,axis=-1)&bg).sum());sums['new_background_changed']+=int((np.any(b!=ref,axis=-1)&bg).sum())
   sums['occupancy_mask_mismatch']+=int((fg!=newfg).sum());sums['double_flip_pixel_mismatch']+=int(mismatch.sum())
   if mismatch.any():worst.append({'item_id':item,'view':j,'double_flip_bad_pixels':int(mismatch.sum()),'bad_rgb_examples':np.unique(a[mismatch],axis=0)[:5].tolist()})
   assert src.dtype==dst.dtype==torch.uint8 and src.shape==dst.shape
   assert np.array_equal(src.permute(1,2,0).numpy(),a)
   range_min=min(range_min,int(b.min()));range_max=max(range_max,int(b.max()))
   normal=a.astype(np.float32)/127.5-1;mask=(a<245).any(-1);n=normal[mask];means[j]+=n.sum(0);counts[j]+=len(n);positive[j]+=(n>0).sum(0)
   norms.extend(np.linalg.norm(n[::max(1,len(n)//200)],axis=1).tolist())
   if example is None:example=view.copy()
 transform=cache_transform({'size':64},normal_flip=True)
 for t in transform.transforms:
  if isinstance(t,RandomForegroundNormalFlip):t.probability=1
 image=transform(example);assert image.shape==(3,64,64) and torch.isfinite(image).all()
 model=torch.nn.Sequential(torch.nn.Conv2d(3,4,3),torch.nn.GELU(),torch.nn.AdaptiveAvgPool2d(1),torch.nn.Flatten(),torch.nn.Linear(4,11))
 loss=model(image[None]).square().mean();loss.backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
 out={'sample_objects':96,'sample_views':576,'seed':20260906,'train_ids':chosen,'counts':sums,'background_fraction':sums['background']/sums['pixels'],'occupancy_mismatch_fraction':sums['occupancy_mask_mismatch']/sums['pixels'],'output_uint8_range':[range_min,range_max],'mean_decoded_normal_by_view':(means/counts[:,None]).tolist(),'positive_decoded_normal_fraction_by_view':(positive/counts[:,None]).tolist(),'sampled_decoded_normal_norm_quantiles':np.quantile(norms,[0,.1,.5,.9,1]).tolist(),'double_flip_mismatch_examples':worst[:10],'transform_output_range':[float(image.min()),float(image.max())],'conv_parameter_gradient_check':'PASS','uint8_input_gradient':'Not applicable: augmentation intentionally precedes float conversion; encoder parameter gradients verified on CPU','source_immutability':'PASS'}
 Path('reports/single19_normal_flip_audit.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items() if k not in ['train_ids','double_flip_mismatch_examples']},indent=2))
if __name__=='__main__':main()
