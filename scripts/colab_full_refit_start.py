"""Execute through colab exec after uploading code.tar.gz and bundle chunks."""
import hashlib,json,subprocess,sys,tarfile
from pathlib import Path

root=Path(globals().get('FULL_REFIT_ROOT','/content/full_refit'))
with tarfile.open(root/'code.tar.gz') as archive:archive.extractall(root,filter='data')
metadata=json.loads((root/'chunks.json').read_text())
with (root/'training.npz').open('wb') as stream:
    for name in metadata['chunks']:stream.write((root/name).read_bytes())
with (root/'training.npz').open('rb') as stream:
    if hashlib.file_digest(stream,'sha256').hexdigest()!=metadata['sha256']:raise ValueError('Bundle checksum mismatch')
if (root/'job.pid').exists():raise RuntimeError('Existing job handle: inspect before any restart')
log=(root/'job.log').open('w')
process=subprocess.Popen([sys.executable,str(root/'scripts/run_colab_full_refit_job.py')],
    cwd=root,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(root/'job.pid').write_text(str(process.pid));print('STARTED',process.pid,flush=True)
