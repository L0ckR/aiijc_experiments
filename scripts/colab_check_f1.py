from pathlib import Path
import subprocess
root=Path('/content/mesh_context');pid=(root/'f1.pid').read_text().strip()
print(subprocess.run(['ps','-p',pid,'-o','pid,etime,stat'],capture_output=True,text=True).stdout)
print((root/'f1.log').read_text()[-6000:])
