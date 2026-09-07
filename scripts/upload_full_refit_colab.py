"""Upload a prepared variant to an existing named Colab session and dispatch."""
import argparse,hashlib,re,subprocess,tarfile,tempfile
from pathlib import Path


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--variant',choices=['siglip','dino'],required=True)
    ap.add_argument('--session',required=True)
    ap.add_argument('--remote-root',default='/content/full_refit')
    ap.add_argument('--resume',action='store_true')
    ap.add_argument('--dispatch-only',action='store_true')
    ap.add_argument('--stage-only',action='store_true');args=ap.parse_args()
    if args.dispatch_only and (not args.resume or args.stage_only):raise ValueError('Dispatch-only requires resume and is not stage-only')
    remote=Path(args.remote_root)
    if remote.parent!=Path('/content') or not remote.name.startswith('full_refit'):
        raise ValueError('Remote staging must be a dedicated /content/full_refit* directory')
    root=Path('outputs/full_refit')/args.variant
    files=['train_full_refit.py','download_refit_pngs.py','run_colab_full_refit_job.py']
    if not args.dispatch_only:
        with tarfile.open(root/'code.tar.gz','w:gz') as archive:
            for path in sorted(Path('src').glob('*.py')):archive.add(path,arcname=str(path))
            for name in files:archive.add(Path('scripts')/name,arcname='scripts/'+name)
    def run(command):
        result=subprocess.run(command,capture_output=True,text=True,timeout=120)
        safe=re.sub(r'(colab-runtime-proxy-token=)[^ &\s]+',r'\1REDACTED',result.stdout+result.stderr)
        if result.returncode:raise RuntimeError(safe[-1500:])
        print(safe[-500:],flush=True)
        return safe
    names=['config.json','png_ranges.json','chunks.json','code.tar.gz']+[p.name for p in sorted(root.glob('training.part.*'))]
    checksums={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in names}
    with tempfile.TemporaryDirectory(prefix='mesh-colab-dispatch-') as directory:
        check=Path(directory)/'prepare.py'
        check.write_text(f"from pathlib import Path\nimport hashlib\np=Path({str(remote)!r})\np.mkdir(exist_ok={args.resume!r})\n"
            "if (p/'job.pid').exists():raise RuntimeError('Job already dispatched; inspect handle before retry')\n"
            f"checksums={checksums!r}\n"
            "for name,digest in checksums.items():\n"
            "    path=p/name\n"
            "    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest()==digest:print('MATCH '+name)\n"
            "print('READY')\n")
        observed=run(['colab','exec','-s',args.session,'-f',str(check),'--timeout','30'])
        matched=set(re.findall(r'^MATCH (.+)$',observed,re.MULTILINE))
    if args.dispatch_only and matched!=set(names):raise ValueError('Dispatch requires every uploaded file to pass SHA256 verification')
    for number,name in enumerate(names,1):
        if name in matched:
            print('VERIFIED_SKIP',name,flush=True);continue
        run(['colab','upload','-s',args.session,str(root/name),str(remote/name)])
        print('UPLOADED',args.variant,number,len(names),flush=True)
    if args.stage_only:
        print('STAGED_ONLY',args.variant,str(remote),flush=True);return
    with tempfile.TemporaryDirectory(prefix='mesh-colab-start-') as directory:
        start=Path(directory)/'start.py'
        start.write_text(f'FULL_REFIT_ROOT={str(remote)!r}\n'+Path('scripts/colab_full_refit_start.py').read_text())
        run(['colab','exec','-s',args.session,'-f',str(start),'--timeout','90'])


if __name__=='__main__':main()
