"""Deterministic additive cache; no authentication, network or running-job changes."""
import argparse,gzip,hashlib,json,os,shutil,tarfile,tempfile
from pathlib import Path


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def canonical(obj):return (json.dumps(obj,sort_keys=True,indent=2)+'\n').encode()


def relative(name):
    p=Path(name)
    if not name or p.is_absolute() or '..' in p.parts or '\\' in name:raise ValueError('Unsafe member path')
    return p


def safe_path(root,name):
    p=Path(root)/relative(name)
    if any(q.is_symlink() for q in (p,*p.parents)):raise ValueError('Symlink destination')
    return p


def atomic_bytes(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,prefix='.cache-',delete=False) as f:
        tmp=Path(f.name);f.write(data);f.flush();os.fsync(f.fileno())
    tmp.replace(path)


def pack(base,out):
    base,out=Path(base),Path(out);out.mkdir(parents=True,exist_ok=True)
    # Existing completed plans are immutable and independently reverified.
    if (out/'manifest.json').exists():return verify(base,out)
    bm=json.loads((base/'manifest.json').read_text());records=[];files={}
    for record in bm['archives']:
        p=safe_path(base,record['name'])
        if p.stat().st_size!=record['bytes'] or sha(p)!=record['sha256']:raise ValueError('Base archive mismatch')
        records.append({**record,'location':'base'})
        with tarfile.open(p,'r:*') as t:
            for member in t:
                relative(member.name)
                if member.isdir():continue
                if not member.isfile() or member.name in files:raise ValueError('Invalid/duplicate base member')
                with t.extractfile(member) as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
                files[member.name]={'bytes':member.size,'sha256':digest}
    sources={'heads/fold_1_frozen.pt':Path('models_siglip2_bce_fold1_v1/fold_1.pt')}
    for p in sorted(Path('src').glob('*.py')):sources['snapshots/current/'+str(p)]=p
    for name in ('finetune_dinov2.py','single19_colab_supervise.py','single19_drive_cache_v2.py'):
        p=Path('scripts')/name
        if p.exists():sources['snapshots/current/'+str(p)]=p
    sources={name:path for name,path in sources.items() if path.is_file() and not path.is_symlink()}
    plan={name:{'bytes':p.stat().st_size,'sha256':sha(p)} for name,p in sorted(sources.items())}
    need=sum(r['bytes']+2048 for r in plan.values())
    if shutil.disk_usage(out).free<need+64*1024**2:raise ValueError('Insufficient local free space')
    target=out/'addon.tar.gz';temporary=out/'addon.tar.gz.partial'
    with temporary.open('wb') as raw,gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0) as zipped,tarfile.open(fileobj=zipped,mode='w|',format=tarfile.USTAR_FORMAT) as tar:
        for name,p in sorted(sources.items()):
            info=tarfile.TarInfo(name);info.size=plan[name]['bytes'];info.mode=0o644
            with p.open('rb') as f:tar.addfile(info,f)
            if sha(p)!=plan[name]['sha256']:raise ValueError('Source changed during packing')
    temporary.replace(target)
    records.append({'name':target.name,'bytes':target.stat().st_size,'sha256':sha(target),'location':'addon','kind':'supplement'})
    if set(files)&set(plan):raise ValueError('Supplement overwrites base members')
    files.update(plan)
    manifest={'version':2,'rows':8964,'base_manifest_sha256':sha(base/'manifest.json'),'archives':records,'files':files,
              'note':'Base cache_v1 unchanged. snapshots/current is an isolated immutable source snapshot; original base config remains fold0. Fold1 head is optional, never implicitly substituted.'}
    atomic_bytes(out/'manifest.json',canonical(manifest));atomic_bytes(out/'manifest.sha256',(sha(out/'manifest.json')+'  manifest.json\n').encode())
    return verify(base,out)


def load(base,addon):
    addon=Path(addon);expected=(addon/'manifest.sha256').read_text().split()[0]
    if sha(addon/'manifest.json')!=expected:raise ValueError('Manifest mismatch')
    m=json.loads((addon/'manifest.json').read_text())
    if m['version']!=2 or sha(Path(base)/'manifest.json')!=m['base_manifest_sha256']:raise ValueError('Wrong base cache')
    names=set()
    for a in m['archives']:
        if a['location'] not in ('base','addon') or len(relative(a['name']).parts)!=1:raise ValueError('Bad archive reference')
        key=(a['location'],a['name'])
        if key in names:raise ValueError('Duplicate archive')
        names.add(key)
    for name in m['files']:relative(name)
    return m


def verify(base,addon):
    m=load(base,addon)
    for a in m['archives']:
        p=safe_path(base if a['location']=='base' else addon,a['name'])
        if p.stat().st_size!=a['bytes'] or sha(p)!=a['sha256']:raise ValueError('Archive hash/size mismatch')
    return {'verified':True,'rows':m['rows'],'files':len(m['files']),'archives':len(m['archives']),
            'base_bytes':sum(a['bytes'] for a in m['archives'] if a['location']=='base'),
            'additive_bytes':sum(p.stat().st_size for p in Path(addon).iterdir() if p.is_file()),'manifest_sha256':sha(Path(addon)/'manifest.json')}


def restore(base,addon,output):
    result=verify(base,addon);m=load(base,addon);output=Path(output)
    if output.is_symlink():raise ValueError('Symlink output')
    output.mkdir(parents=True,exist_ok=True)
    if (output/'job.pid').exists():raise ValueError('Never restore into dispatched job')
    remaining=0
    for name,r in m['files'].items():
        p=safe_path(output,name)
        if not (p.is_file() and p.stat().st_size==r['bytes'] and sha(p)==r['sha256']):remaining+=r['bytes']
    if shutil.disk_usage(output).free<remaining+64*1024**2:raise ValueError('Insufficient restore space')
    seen=set();written=0;skipped=0
    for a in m['archives']:
        archive=Path(base if a['location']=='base' else addon)/a['name']
        with tarfile.open(archive,'r:*') as tar:
            for member in tar:
                relative(member.name)
                if member.isdir():continue
                if not member.isfile() or member.name not in m['files'] or member.name in seen:raise ValueError('Unexpected archive member')
                seen.add(member.name);r=m['files'][member.name];dest=safe_path(output,member.name)
                if member.size!=r['bytes']:raise ValueError('Member size mismatch')
                if dest.is_file() and dest.stat().st_size==r['bytes'] and sha(dest)==r['sha256']:skipped+=1;continue
                dest.parent.mkdir(parents=True,exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=dest.parent,prefix='.cache-',delete=False) as writer:
                    tmp=Path(writer.name)
                    with tar.extractfile(member) as reader:shutil.copyfileobj(reader,writer,1024*1024)
                    writer.flush();os.fsync(writer.fileno())
                if sha(tmp)!=r['sha256']:tmp.unlink();raise ValueError('Extracted hash mismatch')
                tmp.replace(dest);written+=1
    if seen!=set(m['files']):raise ValueError('Missing members')
    result.update(complete=True,written=written,skipped=skipped)
    atomic_bytes(output/'drive_cache_v2_complete.json',canonical(result));return result


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['pack','verify','restore']);p.add_argument('--base',default='outputs/single19_drive_cache');p.add_argument('--addon',default='outputs/single19_drive_cache_addon_v2');p.add_argument('--output')
    a=p.parse_args()
    if a.action=='restore' and not a.output:p.error('--output required')
    result=restore(a.base,a.addon,a.output) if a.action=='restore' else (pack if a.action=='pack' else verify)(a.base,a.addon)
    print(json.dumps(result,sort_keys=True))
if __name__=='__main__':main()
