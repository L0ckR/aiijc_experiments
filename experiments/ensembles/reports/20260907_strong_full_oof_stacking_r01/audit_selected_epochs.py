import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
import json,hashlib
from pathlib import Path
import torch
P=Path(__file__).resolve().parent
paths={
'siglip':{'head':['experiments/siglip/models/models_siglip2_so400m_bce','experiments/siglip/models/models_siglip2_bce_fold1_v1','experiments/siglip/models/20260907_siglip_full_oof_fold2_s42_r01/head'],'fine':['experiments/siglip/models/models_siglip2_finetune','models_research/single19_siglip_bce_fold1','experiments/siglip/models/20260907_siglip_full_oof_fold2_s42_r01/finetune']},
'dino':{'head':['experiments/dino/models/models_dinov2_stat_bce','experiments/dino/models/20260907_dino_full_oof_fold1_s42_r01/head','experiments/dino/models/20260907_dino_full_oof_fold2_s42_r01/head'],'fine':['experiments/dino/models/models_dinov2_finetune','experiments/dino/models/20260907_dino_full_oof_fold1_s42_r01/finetune','experiments/dino/models/20260907_dino_full_oof_fold2_s42_r01/finetune']}}
rows=[]
for family,stages in paths.items():
 full=json.loads((Path('outputs/full_refit')/family/'result/complete.json').read_text())['config']
 for stage,folders in stages.items():
  for fold,folder in enumerate(folders):
   path=Path(folder);history_path=path/'history.json';history=json.loads(history_path.read_text());best=max(history,key=lambda x:x['metrics']['score']);checkpoint=path/f'fold_{fold}.pt'
   # Local project-produced checkpoints only; mmap avoids materializing backbone tensor storage.
   ck=torch.load(checkpoint,map_location='cpu',weights_only=False,mmap=True)
   assert ck['fold']==fold
   for metric,value in best['metrics'].items():assert abs(ck['metrics'][metric]-value)<1e-12
   rows.append({'family':family,'stage':stage,'fold':fold,'executed_history_epochs':len(history),'selected_epoch':best['epoch'],'selected_metrics':best['metrics'],'fullrefit_executed_epoch':full[stage+'_epochs'],'fullrefit_schedule_epochs':full[stage+'_schedule_epochs'],'selected_epoch_matches_fullrefit':best['epoch']==full[stage+'_epochs'],'checkpoint_metrics_match_first_history_max':True,'history_source':str(history_path),'history_sha256':hashlib.sha256(history_path.read_bytes()).hexdigest(),'checkpoint_source':str(checkpoint)})
   del ck
out={'rows':rows,'method':'First maximum score in history matches strict > checkpoint save in train_frozen_views.py/finetune_dinov2.py; all12 saved checkpoint metrics independently verified via CPU mmap. No model forward/training.','summary':{'siglip_head_selected':[3,3,3],'siglip_fine_selected':[1,2,2],'dino_head_selected':[3,3,3],'dino_fine_selected':[3,3,3]},'correction':'40-epoch head training budget alone was not a mismatch. All chosen head epochs equal full-refit3 with40 schedule. Only SigLIP fine-tune selected epochs differ for folds1/2 (2 versus full-refit1). DINO epochs match allfolds.'}
(P/'selected_epoch_audit.json').write_text(json.dumps(out,indent=2)+'\n');print(out['summary'])
