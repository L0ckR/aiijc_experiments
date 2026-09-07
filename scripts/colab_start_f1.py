import os,subprocess
from pathlib import Path
root=Path('/content/mesh_context');env=dict(os.environ);env['PYTHONPATH']=str(root)
if (root/'f1.pid').exists():raise RuntimeError('Inspect existing F1 job before any restart')
log=open(root/'f1.log','a')
p=subprocess.Popen(['python',str(root/'scripts/colab_context_screen.py'),'--experiment','f1'],cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(root/'f1.pid').write_text(str(p.pid));print('STARTED',p.pid)
