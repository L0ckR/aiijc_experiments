"""Bounded existing-rclone upload, sanitized diagnostics, READY commit last."""
import argparse,hashlib,json,subprocess
from pathlib import Path
RCLONE='/home/lockr/.local/bin/rclone'
PHASE='startup'
def call(args,seconds=60):
    try:p=subprocess.run([RCLONE,*args,'--timeout','15s','--contimeout','5s','--retries','1'],capture_output=True,timeout=seconds)
    except subprocess.TimeoutExpired:raise RuntimeError('Drive operation deadline exceeded') from None
    if p.returncode:raise RuntimeError('Drive operation failed; status='+str(p.returncode))
    return p.stdout

def main():
    global PHASE
    p=argparse.ArgumentParser();p.add_argument('--addon',default='outputs/single19_drive_cache_addon_v2');a=p.parse_args();root=Path(a.addon)
    digest=hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest()
    if (root/'manifest.sha256').read_text().split()[0]!=digest:raise ValueError('Manifest mismatch')
    files=[root/name for name in ('addon.tar.gz','manifest.json','manifest.sha256')]
    PHASE='quota'
    quota=json.loads(call(['about','gdrive:','--json'],25));size=sum(f.stat().st_size for f in files)
    if quota.get('free',0)<size+128*1024**2:raise RuntimeError('Drive free-space reserve not satisfied')
    remote='gdrive:ai_challenge_main_stage/cache_addon_v2_'+digest[:12]
    # Content-addressed destination + immutable writes; READY is the commit marker.
    for f in files:
        PHASE='upload_'+f.name
        call(['copyto',str(f),remote+'/'+f.name,'--checksum','--immutable'])
        PHASE='verify_'+f.name
        got=call(['cat',remote+'/'+f.name])
        if hashlib.sha256(got).digest()!=hashlib.sha256(f.read_bytes()).digest():raise RuntimeError('Remote SHA256 mismatch')
        print('REMOTE_SHA256_VERIFIED '+f.name,flush=True)
    ready={'complete':True,'manifest_sha256':digest,'files':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files},'bytes':size,'base':'cache_v1'}
    marker=root/'READY.json';marker.write_text(json.dumps(ready,sort_keys=True,indent=2)+'\n')
    PHASE='commit_READY'
    call(['copyto',str(marker),remote+'/READY.json','--checksum','--immutable'])
    if call(['cat',remote+'/READY.json'])!=marker.read_bytes():raise RuntimeError('Ready marker verification failed')
    report={'complete':True,'remote':remote,'free_before':quota['free'],'uploaded_bytes':size+marker.stat().st_size,'manifest_sha256':digest,'remote_roundtrip_sha256':True}
    Path('reports/single19_drive_cache_v2_upload.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
if __name__=='__main__':
    try:main()
    except Exception as e:
        # Only locally defined fixed messages are printable; no SDK/network exceptions.
        print(json.dumps({'complete':False,'error_type':type(e).__name__,'phase':PHASE,'reason':str(e) if type(e) is RuntimeError else 'Local validation failed'}),flush=True);raise SystemExit(2)
