"""Read-only remote cache audit and temporary full restore; no remote mutation."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='2'
import hashlib,json,subprocess,tempfile,time,sys,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT)
REMOTE='gdrive:ai_challenge_main_stage/cache_addon_v2_40678d0df9c6';RCLONE='/home/lockr/.local/bin/rclone'
report={'remote':REMOTE,'remote_read_only':True,'status':'pending'};started=time.monotonic()
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def call(args,timeout=60):
 p=subprocess.run([RCLONE,*args,'--contimeout','10s','--timeout','30s','--retries','1','--low-level-retries','1'],capture_output=True,timeout=timeout)
 if p.returncode:raise RuntimeError('rclone_read_failed')
 return p.stdout
try:
 listing=json.loads(call(['lsjson',REMOTE,'--files-only']))
 with tempfile.TemporaryDirectory(prefix='single19-drive-v2-audit-') as temp:
  temp=Path(temp);addon=temp/'download';addon.mkdir()
  call(['copy',REMOTE,str(addon),'--transfers','1','--checkers','1','--tpslimit','2'],150)
  ready=json.loads((addon/'READY.json').read_text());manifest=json.loads((addon/'manifest.json').read_text());digest=sha(addon/'manifest.json')
  assert ready['complete'] is True and ready['manifest_sha256']==digest
  assert digest=='40678d0df9c69741c6437ac6f5282dfccef1377c04df7da8303e5b07428c0604'
  assert (addon/'manifest.sha256').read_text().split()[0]==digest
  assert set(ready['files'])=={'addon.tar.gz','manifest.json','manifest.sha256'}
  for name,expected in ready['files'].items():assert sha(addon/name)==expected
  remote_sizes={r['Name']:r['Size'] for r in listing};local_sizes={p.name:p.stat().st_size for p in addon.iterdir()}
  assert remote_sizes==local_sizes and set(remote_sizes)==set(ready['files'])|{'READY.json'}
  assert sum(local_sizes[n] for n in ready['files'])==ready['bytes']
  assert ready['base']=='cache_v1'
  base_remote=json.loads(call(['lsjson','gdrive:ai_challenge_main_stage/cache_v1','--files-only']))
  base_sizes={r['Name']:r['Size'] for r in base_remote}
  base=Path('outputs/single19_drive_cache')
  assert sha(base/'manifest.json')==manifest['base_manifest_sha256']
  for a in manifest['archives']:
   if a['location']=='base':assert base_sizes[a['name']]==a['bytes']
  required=sum(f['bytes'] for f in manifest['files'].values())
  assert shutil.disk_usage(temp).free>required+128*1024**2
  p=subprocess.run([sys.executable,'scripts/single19_drive_cache_v2.py','restore','--base',str(base),'--addon',str(addon),'--output',str(temp/'restored')],capture_output=True,text=True,timeout=240)
  if p.returncode:raise RuntimeError('full_restore_failed')
  restored=json.loads(p.stdout)
  assert restored['complete'] and restored['written']==len(manifest['files']) and restored['skipped']==0
  for name,record in manifest['files'].items():
   f=temp/'restored'/name;assert f.stat().st_size==record['bytes'] and sha(f)==record['sha256']
  report.update(status='pass',manifest_sha256=digest,remote_ready_sha256=sha(addon/'READY.json'),remote_addon_sizes=remote_sizes,remote_base_archive_sizes_match=True,full_restore_verified=True,restored_files=len(manifest['files']),restored_bytes=required,restore=restored,limitation='Remote addon bytes fully downloaded and hashed. Remote base archives checked by listing/size only; full restore used existing local base archives pinned by manifest SHA. This is not a fresh download of all3.5GB remote base bytes.')
except Exception as error:
 report.update(status='failed',error_type=type(error).__name__)
finally:
 report['elapsed_seconds']=time.monotonic()-started
 out=Path('reports/single19_drive_v2_independent_audit.json')
 with out.open('x') as f:f.write(json.dumps(report,indent=2)+'\n')
 out.chmod(0o444);print(json.dumps(report,indent=2),flush=True)
raise SystemExit(0 if report['status']=='pass' else 2)
