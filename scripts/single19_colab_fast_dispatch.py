"""Run in existing Colab kernel after stage-only upload; stream child stdout."""
import hashlib,json,subprocess,sys,tarfile,re
from pathlib import Path

def main(root=Path('/content/single19_aug')):
    root=Path(root)
    if (root/'job.pid').exists():raise RuntimeError('Existing job; inspect instead of restart')
    # An interrupted dispatch is also non-retryable without inspecting its state.
    with (root/'fast_dispatch.claim').open('x') as f:f.write('claimed')
    m=json.loads((root/'chunks.json').read_text())
    with (root/'bundle.tar.gz').open('wb') as out:
        for p in m['chunks']:
            if Path(p['name']).name!=p['name']:raise ValueError('Unsafe chunk path')
            data=(root/p['name']).read_bytes()
            if hashlib.sha256(data).hexdigest()!=p['sha256']:raise ValueError('Chunk hash mismatch')
            out.write(data)
    with (root/'bundle.tar.gz').open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=m['sha256']:raise ValueError('Archive hash mismatch')
    with tarfile.open(root/'bundle.tar.gz') as archive:archive.extractall(root,filter='data')
    overlay=json.loads((root/'fast_overlay.json').read_text())
    expected={'single19_colab_fast_core.py','single19_colab_fast_train.py','single19_colab_fast_runner.py'}
    if set(overlay)!=expected:raise ValueError('Unexpected overlay files')
    for name,sha in overlay.items():
        data=(root/('overlay_'+name)).read_bytes()
        if hashlib.sha256(data).hexdigest()!=sha:raise ValueError('Overlay hash mismatch')
        (root/'scripts'/name).write_bytes(data)
    with (root/'job.log').open('x') as log:
        process=subprocess.Popen([sys.executable,'-u','scripts/single19_colab_fast_runner.py'],cwd=root,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        print('FAST_BOOTSTRAP_DISPATCHED',process.pid,flush=True)
        for line in process.stdout:
            line=re.sub(r'(colab-runtime-proxy-token=)[^ &\s]+',r'\1REDACTED',line)
            log.write(line);log.flush();print(line,end='',flush=True)
        code=process.wait()
    print('FAST_BOOTSTRAP_EXIT',code,flush=True)
    if code:raise RuntimeError('Bootstrap failed; inspect job.log/job_status.json')

if __name__=='__main__':main()
