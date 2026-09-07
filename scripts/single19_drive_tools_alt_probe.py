from pathlib import Path
import json,subprocess,hashlib
p=Path('/content/single19_tools/fusermount3_installed.json')
print('INSTALL_RECORD',p.read_text() if p.exists() else 'missing',flush=True)
h=Path('/content/single19_tools/fusermount3')
print('HELPER_EXISTS',h.exists(),flush=True)
print('STAGE_FILES',[str(x.relative_to('/content/single19_tools')) for x in Path('/content/single19_tools/fuse3_package').rglob('*') if x.is_file()][:30],flush=True)
if h.exists():
 print('SHA256',hashlib.sha256(h.read_bytes()).hexdigest(),flush=True)
 print(subprocess.check_output([str(h),'--version'],text=True,timeout=10),flush=True)
