"""Detached Colab worker: explicit install/download/train status and failures."""
import json,subprocess,sys,time
from pathlib import Path

root=Path.cwd()
def status(stage,**extra):
    (root/'job_status.json').write_text(json.dumps({'stage':stage,'time':time.time(),**extra}))
    print('STAGE',stage,flush=True)

try:
    status('installing')
    subprocess.run([sys.executable,'-m','pip','install','timm==1.0.29','pandas','scipy','scikit-learn','requests'],check=True)
    with (root/'environment.txt').open('w') as out:
        subprocess.run([sys.executable,'-m','pip','freeze'],stdout=out,check=True)
    status('downloading_pngs')
    subprocess.run([sys.executable,'scripts/download_refit_pngs.py'],check=True)
    status('training_all_rows')
    subprocess.run([sys.executable,'scripts/train_full_refit.py'],check=True)
    status('complete')
except Exception as error:
    status('failed',error=str(error));raise
