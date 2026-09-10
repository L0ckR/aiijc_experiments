"""Freeze a completed outer0 last4 SigLIP checkpoint into a B1 descriptor cache."""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd, torch
from timm.layers import set_reentrant_ckpt
from scripts.evaluate_dino_dense_depth_extended import transform_geometry
from scripts.finetune_dinov2_v2 import cache_transform
from scripts.nested_seven_gpu_producer_v2 import load_external
from scripts.probe_siglip_kd_continuation_r01 import descriptor
from scripts.train_nested_stack7_distill_r01 import sha, write_json
from scripts.train_v2 import loader, seed_everything
from src.data_v2 import MultiViewDatasetStrict
from src.dino_stat_net_v2 import DinoStatNetV2
from src.precision_contract import apply_precision_contract, training_precision_contract
from src.tabular_pipeline import assemble, cleaned_geometry

def pinned(c):
 for p,h in c['input_sha256'].items():
  if sha(p)!=h: raise ValueError('pin '+p)

def image_hashes(ids, root):
 return {x:sha(Path(root)/(x+'.png')) for x in ids}

def validate_continuation(c, ck, ids):
 results=json.loads(Path(c['continuation_results']).read_text());audit=json.loads(Path(c['independent_audit_results']).read_text());audit_cfg=json.loads(Path(c['independent_audit_config']).read_text())
 if sha(c['continuation_results'])!=c['continuation_results_sha256'] or results.get('status')!='completed' or results.get('config_sha256')!=c['parent_config_sha256']:raise ValueError('continuation results')
 if sha(c['independent_audit_results'])!=c['independent_audit_results_sha256'] or audit.get('status')!='passed' or audit.get('all_four_full_raw_exact') is not True or audit.get('all_four_binary_exact') is not True:raise ValueError('independent audit result')
 expected={f'o0_{a}_seed{s}' for s in (42,43) for a in ('head','last4')}
 if sha(c['independent_audit_config'])!=c['independent_audit_config_sha256'] or audit_cfg.get('producer_results_sha256')!=c['continuation_results_sha256'] or set(audit_cfg.get('checkpoint_sha256',{}))!=expected or audit_cfg['checkpoint_sha256'][f'o0_last4_seed{c["seed"]}']!=c['checkpoint_sha256']:raise ValueError('independent audit binding')
 plan_doc=json.loads(Path(c['splits']).read_text());plan=plan_doc['outer_splits'][0];dev,cal,held=[plan[k] for k in ('dev_ids','cal_ids','held_ids')]
 if len(dev)+len(cal)+len(held)!=8964 or len(set(dev+cal+held))!=8964 or set(dev+cal+held)!=set(ids) or ids!=plan_doc['item_ids']:raise ValueError('split/canonical IDs')
 matches=[r for r in results.get('training_runs',[]) if r.get('seed')==c['seed'] and r.get('arm')=='last4']
 if len(matches)!=1 or matches[0].get('checkpoint')!=c['checkpoint'] or matches[0].get('checkpoint_sha256')!=c['checkpoint_sha256']:raise ValueError('training run checkpoint')
 if ck.get('training_ids')!=dev or ck.get('calibration_ids')!=cal or ck.get('held_ids')!=held or ck.get('config_sha256')!=c['parent_config_sha256']:raise ValueError('checkpoint partitions/config')

def main(path):
 c=json.loads(path.read_text()); start=sha(path);pinned(c)
 out=Path(c['output']);
 if out.exists(): raise FileExistsError('fresh output')
 ck=torch.load(c['checkpoint'],map_location='cpu',weights_only=False)
 if sha(c['checkpoint'])!=c['checkpoint_sha256'] or (ck.get('outer'),ck.get('seed'),ck.get('arm'),ck.get('epochs')) != (0,c['seed'],'last4',3): raise ValueError('last4 endpoint/provenance')
 ids=pd.read_csv(c['labels'],dtype={'item_id':str},usecols=['item_id']).item_id.astype(str).tolist()
 if len(ids)!=8964 or len(set(ids))!=8964: raise ValueError('canonical IDs')
 validate_continuation(c,ck,ids)
 g=transform_geometry(cleaned_geometry(assemble(Path(c['data_root']),'train')[0]),ids,ck['geometry_preprocessing'])
 images={x:Path(c['image_root'])/(x+'.png') for x in ids};manifest=json.loads(Path(c['image_hash_manifest']).read_text())
 if image_hashes(ids,c['image_root'])!=manifest:raise ValueError('PNG manifest')
 gf=pd.DataFrame(g,columns=ck['geometry_preprocessing']['columns']);gf.insert(0,'item_id',ids)
 ds=MultiViewDatasetStrict(pd.DataFrame({'item_id':ids}),images,gf,384,False,'none');ds.transform=cache_transform(json.loads(Path(c['cache_config']).read_text()))
 out.mkdir(parents=True);torch.set_num_threads(2);set_reentrant_ckpt(False);seed_everything(c['seed']);apply_precision_contract(training_precision_contract())
 m=DinoStatNetV2(766,384,False,4,backbone=c['backbone']);load_external(m.backbone,c['backbone_config']);m.load_state_dict(ck['model'],strict=True);m.cuda().eval()
 arr=np.lib.format.open_memmap(out/'descriptors.npy',mode='w+',dtype=np.float16,shape=(8964,6,2304))
 written=0
 with torch.inference_mode():
  for i,b in enumerate(loader(ds,1,2)):
   if b['item_id']!=[ids[i]]:raise ValueError('order')
   value=descriptor(m.backbone,b['images'].cuda())[0].cpu().numpy().astype(np.float16);assert value.shape==(6,2304) and np.isfinite(value).all();arr[i]=value;written+=1
   if (i+1)%512==0: print(json.dumps({'seed':c['seed'],'rows':i+1}),flush=True)
 arr.flush();del arr
 if written!=8964:raise ValueError('incomplete descriptor rows')
 saved=np.load(out/'descriptors.npy',mmap_mode='r');
 if saved.shape!=(8964,6,2304) or saved.dtype!=np.float16 or not np.isfinite(saved).all():raise ValueError('invalid completed descriptor cache')
 del saved;np.savetxt(out/'ids.csv',np.asarray(ids),fmt='%s',header='item_id',comments='')
 if sha(path)!=start:raise ValueError('config changed')
 pinned(c);validate_continuation(c,ck,ids)
 if image_hashes(ids,c['image_root'])!=manifest:raise ValueError('PNG bytes changed during extraction')
 write_json(out/'complete.json',{'status':'completed','rows':8964,'shape':[8964,6,2304],'dtype':'float16','seed':c['seed'],'checkpoint_sha256':sha(c['checkpoint']),'descriptors_sha256':sha(out/'descriptors.npy'),'ids_sha256':sha(out/'ids.csv'),'config_sha256':start,'precision_contract':training_precision_contract()})
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--config',type=Path,required=True);main(a.parse_args().config)
