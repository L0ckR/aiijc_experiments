import subprocess
from pathlib import Path
root=Path('/content/mesh_context');pid=int((root/'width.pid').read_text())
print(subprocess.run(['ps','-p',str(pid),'-o','pid,etime,stat'],capture_output=True,text=True).stdout)
print((root/'width.log').read_text()[-6000:])
