import os, subprocess
from pathlib import Path
root=Path('/content/mesh_context');env=dict(os.environ);env['PYTHONPATH']=str(root)
if (root/'mixup.pid').exists():raise RuntimeError('Inspect existing mixup job before restart')
log=open(root/'mixup.log','a')
p=subprocess.Popen(['python',str(root/'scripts/colab_context_screen.py'),'--experiment','mixup'],cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(root/'mixup.pid').write_text(str(p.pid));print('STARTED',p.pid)
