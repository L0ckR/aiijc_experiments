"""Read-only mounted Drive -> verified local cache -> idle restored job. No auth/job dispatch."""
import argparse,hashlib,json,os,shutil,signal,tarfile,tempfile,types
from pathlib import Path
MANIFEST_SHA='40678d0df9c69741c6437ac6f5282dfccef1377c04df7da8303e5b07428c0604'
READY_SHA='a003d8d56d6912bab6038e29bdfd9560ccd23291bdb8ae0f42f61766a6a58aca'
BASE_SHA='a6f63f70f968d07d2071196b29129e0e2216d339d640ee88bced87446b99844e'
RESTORER_SHA='2017193e78f1c888ecaea84cec10fbadeef84b708ef860241d904053162c06d1'
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def metadata(base,addon,base_ready=None):
    base,addon=Path(base),Path(addon)
    # Pin commit bytes, not merely a user-writable boolean.
    if sha(addon/'READY.json')!=READY_SHA:raise ValueError('Missing or changed additive READY')
    ready=json.loads((addon/'READY.json').read_text())
    if ready.get('complete') is not True or ready.get('manifest_sha256')!=MANIFEST_SHA:raise ValueError('Incomplete READY')
    if set(ready['files'])!={'addon.tar.gz','manifest.json','manifest.sha256'}:raise ValueError('Incomplete file list')
    for name,digest in ready['files'].items():
        if sha(addon/name)!=digest:raise ValueError('Additive SHA mismatch')
    if sha(addon/'manifest.json')!=MANIFEST_SHA or sha(base/'manifest.json')!=BASE_SHA:raise ValueError('Pinned manifest mismatch')
    bready=json.loads(Path(base_ready or base/'READY.json').read_text())
    if bready.get('rows')!=8964 or bready.get('archive_count')!=19 or bready.get('archive_manifest_sha256')!=BASE_SHA:raise ValueError('Base READY mismatch')
    m=json.loads((addon/'manifest.json').read_text())
    if m['base_manifest_sha256']!=BASE_SHA or m['rows']!=8964:raise ValueError('Unexpected cache identity')
    for a in m['archives']:
        if a['location'] not in ('base','addon') or Path(a['name']).name!=a['name']:raise ValueError('Unsafe archive reference')
        p=(base if a['location']=='base' else addon)/a['name']
        if p.stat().st_size!=a['bytes']:raise ValueError('Incomplete archive size')
    return m

def copy_verified(source,destination,digest,size):
    destination=Path(destination)
    if any(p.is_symlink() for p in [destination,*destination.parents]):raise ValueError('Symlink stage path')
    if destination.exists() and destination.stat().st_size==size and sha(destination)==digest:return 'reused'
    destination.parent.mkdir(parents=True,exist_ok=True)
    tmp=None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent,prefix='.download-',delete=False) as f:
            tmp=Path(f.name)
            with Path(source).open('rb') as reader:shutil.copyfileobj(reader,f,4*1024**2)
            f.flush();os.fsync(f.fileno())
        if tmp.stat().st_size!=size or sha(tmp)!=digest:raise ValueError('Downloaded archive checksum mismatch')
        tmp.replace(destination);return 'copied'
    finally:
        if tmp is not None:tmp.unlink(missing_ok=True)

def bootstrap(base,addon,stage,output):
    m=metadata(base,addon);stage,output=Path(stage),Path(output)
    if (output/'job.pid').exists():raise ValueError('Never modify dispatched job')
    if stage==output or stage in output.parents or output in stage.parents:raise ValueError('Use separate stage and output')
    stage.mkdir(parents=True,exist_ok=True)
    required=sum(a['bytes'] for a in m['archives'])+sum(f['bytes'] for f in m['files'].values())+128*1024**2
    # Conservative on resume; do not silently exhaust disk due to underestimated cached files.
    if shutil.disk_usage(stage).free<required:raise ValueError('Need approximately7.3GB free local space')
    for location,source in [('base',Path(base)),('addon',Path(addon))]:
        for name in (['manifest.json'] if location=='base' else ['manifest.json','manifest.sha256','READY.json']):
            p=source/name;copy_verified(p,stage/location/name,sha(p),p.stat().st_size)
    for a in m['archives']:
        source=Path(base if a['location']=='base' else addon)/a['name']
        status=copy_verified(source,stage/a['location']/a['name'],a['sha256'],a['bytes'])
        print(json.dumps({'archive':a['name'],'status':status}),flush=True)
    with tarfile.open(stage/'addon/addon.tar.gz') as t:
        code=t.extractfile('snapshots/current/scripts/single19_drive_cache_v2.py').read()
    if hashlib.sha256(code).hexdigest()!=RESTORER_SHA:raise ValueError('Untrusted restore code')
    module=types.ModuleType('pinned_drive_restore');exec(compile(code,'pinned_drive_restore','exec'),module.__dict__)
    result=module.restore(stage/'base',stage/'addon',output)
    print(json.dumps({'restore_complete':True,'rows':result['rows'],'job_dispatched':False}),flush=True)
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--base',default='/content/drive/MyDrive/ai_challenge_main_stage/cache_v1');p.add_argument('--addon',default='/content/drive/MyDrive/ai_challenge_main_stage/cache_addon_v2_40678d0df9c6');p.add_argument('--stage',default='/content/single19_drive_local_v2');p.add_argument('--output',default='/content/single19_restored');p.add_argument('--metadata-only',action='store_true');p.add_argument('--base-ready');p.add_argument('--deadline-seconds',type=int,default=1800);a=p.parse_args()
    if a.deadline_seconds<1:p.error('Positive deadline required')
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Bootstrap deadline exceeded')));signal.alarm(a.deadline_seconds)
    if a.metadata_only:
        m=metadata(a.base,a.addon,a.base_ready);print(json.dumps({'metadata_ready':True,'rows':m['rows'],'archives':len(m['archives']),'base_archive_sha_checked':False}),flush=True)
    else:
        for name in (a.stage,a.output):
            path=Path(name)
            if path.parent!=Path('/content') or not path.name.startswith('single19_'):p.error('Use dedicated /content/single19_* stage and output directories')
        bootstrap(a.base,a.addon,a.stage,a.output)
if __name__=='__main__':main()
