"""Reviewed OpenShape-only Drive upload; immutable files, full roundtrip, READY last."""
import hashlib,json,os,subprocess,tarfile,tempfile,time,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
RCLONE='/home/lockr/.local/bin/rclone'
REPORT=ROOT/'reports/single19_openshape_drive_upload.json'
PHASE='preflight'

def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def atomic(p,r):
 temp=Path(str(p)+'.tmp');temp.write_text(json.dumps(r,indent=2));temp.replace(p)

def call(args,seconds=60,stdout=None):
 try:r=subprocess.run([RCLONE,*args,'--timeout','30s','--contimeout','10s','--retries','1','--low-level-retries','1'],stdout=stdout or subprocess.PIPE,stderr=subprocess.PIPE,timeout=seconds)
 except subprocess.TimeoutExpired:raise RuntimeError('Bounded Drive operation timed out') from None
 if r.returncode:raise RuntimeError('Drive operation failed with exitcode '+str(r.returncode))
 return r.stdout

def roundtrip(remote,path):
 # Full remote bytes streamed to temporary disk, never to logs or RAM capture.
 with tempfile.TemporaryFile(dir=ROOT/'outputs') as f:
  call(['cat',remote],1800,stdout=f);f.seek(0);digest=hashlib.file_digest(f,'sha256').hexdigest();f.seek(0,2);size=f.tell()
 if digest!=sha(path) or size!=path.stat().st_size:raise RuntimeError('Remote SHA/size verification failed')

def exact_review(protocol,review):
 fields=['package_manifest_sha256','package_archive_sha256','point_cache_manifest_sha256','point_cache_content_key']
 if review.get('status')!='pass' or any(review.get(k)!=protocol.get(k) for k in fields):raise ValueError('Exact final review missing')

def main():
 global PHASE
 os.chdir(ROOT);started=time.monotonic();protocol=json.loads(Path('reports/single19_openshape_launch_protocol.json').read_text());review=json.loads(Path('reports/single19_openshape_independent_review.json').read_text());exact_review(protocol,review)
 package=Path(protocol['package']);cache=Path(protocol['point_cache']);archive=ROOT/'reports/single19_openshape_package.tar.gz'
 if sha(package/'manifest.json')!=protocol['package_manifest_sha256'] or sha(archive)!=protocol['package_archive_sha256'] or sha(cache/'complete.json')!=protocol['point_cache_manifest_sha256']:raise ValueError('Reviewed input changed')
 for name,h in protocol['source_sha256'].items():
  if sha(name)!=h:raise ValueError('Reviewed source drift')
 manifest=json.loads((package/'manifest.json').read_text())
 for name,h in manifest['sha256'].items():
  if not (package/name).resolve().is_relative_to(package) or sha(package/name)!=h:raise ValueError('Package manifest drift')
 with tarfile.open(archive) as tar:
  for member in tar.getmembers():
   p=Path(member.name)
   if p.is_absolute() or '..' in p.parts or member.issym() or member.islnk():raise ValueError('Unsafe archive')
   if member.isfile() and (p.suffix in {'.pt','.pth','.bin','.safetensors','.env','.pem','.key'} or any(word in p.name.lower() for word in ['credential','token','secret','rclone.conf'])):raise ValueError('Forbidden uploaded member')
 from src.single19_openshape_cache import verify_cache
 config=json.loads((package/'config.json').read_text());ids=sum([config['parts'][p] for p in ['train','calibration','screen']],[]);array,_=verify_cache(cache,ids,config['npz_sha256'],sha(package/'src/single19_openshape_gate.py'));del array
 inputs={'points.npy':cache/'points.npy','complete.json':cache/'complete.json','package.tar.gz':archive}
 transfer={'version':1,'rows':3074,'point_cache_content_key':protocol['point_cache_content_key'],'point_cache_manifest_sha256':protocol['point_cache_manifest_sha256'],'package_manifest_sha256':protocol['package_manifest_sha256'],'package_archive_sha256':protocol['package_archive_sha256'],'files':{n:{'bytes':p.stat().st_size,'sha256':sha(p)} for n,p in inputs.items()},'contains_pretrained_weights':False,'contains_credentials':False}
 encoded=(json.dumps(transfer,sort_keys=True,indent=2)+'\n').encode();digest=hashlib.sha256(encoded).hexdigest();stage=ROOT/'outputs'/('single19_openshape_drive_'+digest[:16]);stage.mkdir(parents=True,exist_ok=False);(stage/'manifest.json').write_bytes(encoded);inputs['manifest.json']=stage/'manifest.json';remote='gdrive:ai_challenge_main_stage/openshape_'+digest
 atomic(REPORT,{'complete':False,'stage':'verified_local','pid':os.getpid(),'remote':remote,'manifest_sha256':digest})
 PHASE='quota';quota=json.loads(call(['about','gdrive:','--json'],60));size=sum(p.stat().st_size for p in inputs.values())
 if quota.get('free',0)<size+128*2**20:raise RuntimeError('Drive free space reserve not satisfied')
 for name,path in inputs.items():
  PHASE='upload_'+name;atomic(REPORT,{'complete':False,'stage':PHASE,'pid':os.getpid(),'remote':remote,'manifest_sha256':digest});print(PHASE,flush=True)
  call(['copyto',str(path),remote+'/'+name,'--immutable','--checksum','--drive-chunk-size','16M'],1800)
  PHASE='readback_'+name;atomic(REPORT,{'complete':False,'stage':PHASE,'pid':os.getpid(),'remote':remote,'manifest_sha256':digest});roundtrip(remote+'/'+name,path);print('REMOTE_SHA_SIZE_VERIFIED',name,flush=True)
 ready={'complete':True,'manifest_sha256':digest,'rows':3074,'files':{n:{'sha256':sha(p),'bytes':p.stat().st_size} for n,p in inputs.items()},'package_manifest_sha256':protocol['package_manifest_sha256'],'point_cache_content_key':protocol['point_cache_content_key']};atomic(stage/'READY.json',ready)
 PHASE='commit_READY';call(['copyto',str(stage/'READY.json'),remote+'/READY.json','--immutable','--checksum'],60);roundtrip(remote+'/READY.json',stage/'READY.json')
 listing=json.loads(call(['lsjson',remote,'--files-only'],60));expected={n:p.stat().st_size for n,p in inputs.items()};expected['READY.json']=(stage/'READY.json').stat().st_size
 if {r['Name']:r['Size'] for r in listing}!=expected:raise RuntimeError('Remote final file set mismatch')
 atomic(REPORT,{'complete':True,'stage':'complete','remote':remote,'manifest_sha256':digest,'ready_sha256':sha(stage/'READY.json'),'files':ready['files'],'all_remote_bytes_read_back':True,'uploaded_bytes':sum(expected.values()),'seconds':time.monotonic()-started,'GPU':False,'Colab_assignment_changed':False,'weights_uploaded':False});print('OPENSHAPE_DRIVE_READY',remote,flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:
  atomic(REPORT,{'complete':False,'stage':'failed','phase':PHASE,'error_type':type(e).__name__,'reason':str(e) if type(e) is RuntimeError else 'Local validation failed; no raw network diagnostics'});print('UPLOAD_FAILED',PHASE,type(e).__name__,flush=True);raise SystemExit(2)
