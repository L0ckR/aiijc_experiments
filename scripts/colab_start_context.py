import os,subprocess,tarfile,json,hashlib
from pathlib import Path
root=Path('/content/mesh_context');root.mkdir(exist_ok=True)
manifest=Path('/content/chunks.json')
if manifest.exists():
    metadata=json.loads(manifest.read_text())
    with (root/'screen.npz').open('wb') as destination:
        for name in metadata['chunks']:
            destination.write((Path('/content')/name).read_bytes())
    with (root/'screen.npz').open('rb') as stream:
        assert hashlib.file_digest(stream,'sha256').hexdigest()==metadata['sha256']
for name in (['code.tar.gz'] if manifest.exists() else ['screen.npz','code.tar.gz']):
    source=Path('/content')/name
    if source.exists():source.replace(root/name)
with tarfile.open(root/'code.tar.gz') as t:t.extractall(root,filter='data')
env=dict(os.environ);env['PYTHONPATH']=str(root)
log=open(root/'train.log','a')
process=subprocess.Popen(['python',str(root/'scripts/colab_context_screen.py')],cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(root/'pid').write_text(str(process.pid));print('STARTED',process.pid)
