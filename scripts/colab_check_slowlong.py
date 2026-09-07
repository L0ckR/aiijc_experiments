import subprocess
from pathlib import Path
root=Path('/content/mesh_context');pid=int((root/'slowlong.pid').read_text())
print(subprocess.run(['ps','-p',str(pid),'-o','pid,etime,stat'],capture_output=True,text=True).stdout)
print((root/'slowlong.log').read_text()[-6000:])
