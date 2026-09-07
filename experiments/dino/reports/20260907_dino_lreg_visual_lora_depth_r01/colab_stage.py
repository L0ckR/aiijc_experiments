"""Run only after authenticated payload upload/extraction; prepares files, never trains."""
from pathlib import Path
import json,subprocess,sys,shutil
from huggingface_hub import snapshot_download
root=Path.cwd();report=root/'experiments/dino/reports/20260907_dino_lreg_visual_lora_depth_r01'
print(subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,memory.used','--format=csv,noheader'],text=True),flush=True)
cfg=json.loads((report/'config.json').read_text())
snapshot_download('timm/'+cfg['backbone'],revision=cfg['pretrained_revision'],allow_patterns=['config.json','model.safetensors'])
stage=root/'image_stage';stage.mkdir(exist_ok=True);shutil.copyfile(report/'png_ranges.json',stage/'png_ranges.json')
subprocess.run([sys.executable,'scripts/download_refit_pngs.py','--root',str(stage)],check=True)
dest=root/'data/AIC_data/train';dest.parent.mkdir(parents=True,exist_ok=True)
if not dest.exists():dest.symlink_to(stage/'images',target_is_directory=True)
print('STAGED_NO_TRAINING: launch separate first16 resource gate after review',flush=True)
