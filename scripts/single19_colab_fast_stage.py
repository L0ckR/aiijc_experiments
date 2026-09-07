"""Upload existing 61 MB bundle and tiny overlay; never allocate or dispatch."""
import argparse,hashlib,json,subprocess,sys,tempfile,re,shlex,shutil
from pathlib import Path

def safe_run(command):
    try:
        result=subprocess.run(command,check=False,capture_output=True,text=True,timeout=120)
    except subprocess.TimeoutExpired:
        raise RuntimeError('Staging CLI timeout; inspect remote state before retry') from None
    safe=re.sub(r'(colab-runtime-proxy-token=)[^ &\s]+',r'\1REDACTED',result.stdout+result.stderr)
    print(safe, end='' if safe.endswith('\n') else '\n',flush=True)
    if result.returncode:raise RuntimeError('Staging CLI failed; see redacted output')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--session',required=True);ap.add_argument('--resume',action='store_true');args=ap.parse_args()
    command=[sys.executable,'scripts/single19_colab_upload.py','--session',args.session,'--stage-only']
    if args.resume:command+=['--resume']
    # Existing uploader itself bounds/redacts each operation; its multi-chunk job may take >120s.
    subprocess.run(command,check=True)
    executable=shutil.which('colab')
    if not executable:raise FileNotFoundError('colab executable not installed')
    shebang=Path(executable).read_text().splitlines()[0]
    if not shebang.startswith('#!'):raise ValueError('Cannot resolve CLI interpreter')
    cli=shlex.split(shebang[2:])+[str(Path('scripts/single19_colab_bounded.py').resolve())]
    names=['single19_colab_fast_core.py','single19_colab_fast_train.py','single19_colab_fast_runner.py']
    hashes={n:hashlib.sha256((Path('scripts')/n).read_bytes()).hexdigest() for n in names}
    with tempfile.TemporaryDirectory() as d:
        manifest=Path(d)/'fast_overlay.json';manifest.write_text(json.dumps(hashes,indent=2))
        transfers=[(Path('scripts')/n,'overlay_'+n) for n in names]+[(manifest,'fast_overlay.json'),(Path('scripts/single19_colab_fast_dispatch.py'),'fast_dispatch.py')]
        for source,target in transfers:
            safe_run(cli+['upload','-s',args.session,str(source),'/content/single19_aug/'+target])
    print('FAST_PIPELINE_READY: execute /content/single19_aug/fast_dispatch.py in the existing runtime kernel; this staging command did not dispatch.',flush=True)

if __name__=='__main__':main()
