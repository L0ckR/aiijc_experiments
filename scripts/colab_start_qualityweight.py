import os, subprocess
from pathlib import Path
root=Path('/content/mesh_context');env=dict(os.environ);env['PYTHONPATH']=str(root)
if (root/'qualityweight.pid').exists():raise RuntimeError('Inspect existing qualityweight job before restart')
log=open(root/'qualityweight.log','a')
p=subprocess.Popen(['python',str(root/'scripts/colab_context_screen.py'),'--experiment','qualityweight'],cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(root/'qualityweight.pid').write_text(str(p.pid));print('STARTED',p.pid)
