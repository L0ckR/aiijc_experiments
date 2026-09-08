"""Build the small recovery bundle from tracked evidence, outside the repository."""
import argparse,hashlib,json,shutil,tarfile
from pathlib import Path

def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);a=ap.parse_args()
 report=Path('experiments/ensembles/reports/20260908_stat10_colab_execution_r03');old=report.with_name('20260908_stat10_colab_execution_r01');c=json.loads((report/'config.json').read_text());out=Path(a.output);out.mkdir(parents=True,exist_ok=False);payload=out/'payload';payload.mkdir()
 files={'scripts/reproduce_stat10_from_raw_r03.py':Path('scripts/reproduce_stat10_from_raw_r03.py'),'config_recovery_r03.json':report/'config.json'}
 for name in c['fresh_feature_sha256']:files['result/'+name]=old/'result'/name
 for name in c['prior_evidence_sha256']:files['prior_execution_r01/'+name]=(report/name if name=='lineage.json' else old/name)
 for target,source in files.items():
  dest=payload/target;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,dest)
 for name,h in c['fresh_feature_sha256'].items():assert sha(payload/'result'/name)==h
 for name,h in c['prior_evidence_sha256'].items():assert sha(payload/'prior_execution_r01'/name)==h
 archive=out/'recovery_payload.tar'
 with tarfile.open(archive,'w') as tar:
  for p in sorted(payload.rglob('*')):
   if p.is_file():
    info=tar.gettarinfo(str(p),arcname=str(p.relative_to(payload)));info.mtime=0;info.uid=info.gid=0;info.uname=info.gname='';info.mode=0o644
    with p.open('rb') as f:tar.addfile(info,f)
 manifest={'archive':str(archive),'bytes':archive.stat().st_size,'sha256':sha(archive),'runner_sha256':sha(files['scripts/reproduce_stat10_from_raw_r03.py']),'config_sha256':sha(report/'config.json')};(report/'recovery_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(manifest))
if __name__=='__main__':main()
