from pathlib import Path
import subprocess
root=Path('/content/mesh_context')
pid=(root/'pid').read_text().strip()
print(subprocess.run(['ps','-p',pid,'-o','pid,etime,stat'],capture_output=True,text=True).stdout)
log=root/'train.log'
print(log.read_text()[-6000:] if log.exists() else 'No log yet')
