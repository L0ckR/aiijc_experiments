import os, subprocess
from pathlib import Path
root=Path('/content/mesh_context');env=dict(os.environ);env['PYTHONPATH']=str(root)
if (root/'slowlong.pid').exists():raise RuntimeError('Inspect existing slowlong job before restart')
log=open(root/'slowlong.log','a')
p=subprocess.Popen(['python',str(root/'scripts/colab_context_screen.py'),'--experiment','slowlong'],cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(root/'slowlong.pid').write_text(str(p.pid));print('STARTED',p.pid)
