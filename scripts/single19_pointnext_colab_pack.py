"""CPU package refresh only; no installation, network, GPU or dispatch."""
from pathlib import Path
import hashlib,json,shutil,gzip,tarfile
ROOT=Path(__file__).resolve().parents[1]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=ROOT/'reports/single19_pointnext_colab_package'
 for source,target in [('single19_pointnext_colab_gate.py','gate.py'),('single19_pointnext_colab_bootstrap.py','bootstrap.py')]:shutil.copy2(ROOT/'scripts'/source,p/target)
 files={q.name:digest(q) for q in p.iterdir() if q.is_file() and q.name!='manifest.json'};(p/'manifest.json').write_text(json.dumps({'sha256':files},indent=2))
 archive=Path(str(p)+'.tar.gz')
 with archive.open('wb') as raw,gzip.GzipFile(fileobj=raw,mode='wb',mtime=0,filename='') as gz,tarfile.open(fileobj=gz,mode='w') as tar:
  for q in sorted(p.iterdir()):
   assert q.is_file() and not q.is_symlink();info=tar.gettarinfo(q,arcname=q.name);info.uid=info.gid=0;info.uname=info.gname='';info.mtime=0;info.mode=0o644
   with q.open('rb') as f:tar.addfile(info,f)
 prep=ROOT/'reports/single19_pointnext_colab_preparation.json';r=json.loads(prep.read_text());r.update(archive_sha256=digest(archive),archive_bytes=archive.stat().st_size,manifest_sha256=digest(p/'manifest.json'),files=len(files),pack_script_sha256=digest(Path(__file__)));prep.write_text(json.dumps(r,indent=2));print(r['archive_sha256'],r['archive_bytes'])
if __name__=='__main__':main()
