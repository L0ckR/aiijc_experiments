"""Offline audit of exact staged package bytes; temporary extraction only."""
import hashlib,json,shutil,tarfile,tempfile
from pathlib import Path
import numpy as np

def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 archive=Path('reports/single19_giant_compact_package.tar.gz');prep=json.loads(Path('reports/single19_giant_compact_preparation.json').read_text())
 assert archive.stat().st_size==prep['archive_bytes'] and sha(archive)==prep['archive_sha256']
 with tempfile.TemporaryDirectory(prefix='single19-giant-audit-') as d:
  root=Path(d);seen=set()
  with tarfile.open(archive) as tar:
   for m in tar:
    p=Path(m.name)
    if p.is_absolute() or '..' in p.parts or '\\' in m.name or not m.isfile() or m.name in seen:raise ValueError('Unsafe/nonregular/duplicate member')
    seen.add(m.name);dest=root/p
    if not dest.resolve().is_relative_to(root):raise ValueError('Traversal')
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tar.extractfile(m) as source,dest.open('wb') as target:shutil.copyfileobj(source,target)
  manifest=json.loads((root/'manifest.json').read_text())['sha256']
  assert set(manifest)|{'manifest.json'}==seen
  for name,h in manifest.items():assert sha(root/name)==h
  source=(root/'scripts/single19_giant_compact.py').read_text();config=json.loads((root/'config.json').read_text())
  assert sha(root/'scripts/single19_giant_compact.py')==prep['source_sha256']
  data=np.load(root/'data.npz',allow_pickle=False);expected=json.loads(Path('reports/siglip_quality_rank_control/manifest.json').read_text())
  ids=sum([expected['parts'][k]['ids'] for k in ('train','calibration','screen')],[])
  assert data['ids'].tolist()==ids and len(set(ids))==3074
  assert config['parts']=={k:expected['parts'][k]['ids'] for k in ('train','calibration','screen')}
  assert np.isfinite(data['g']).all() and np.isfinite(data['y']).all()
  required=["'drive_cache_v2_complete.json'","'files':9045","'archives':20","'rows':8964","sha(paths[i])!=config['png_sha256'][i]","sha(p)!=WEIGHT_SHA[key]","os.environ['HF_HUB_OFFLINE']='1'","matched_head(","torch.cuda.mem_get_info()"]
  assert all(s in source for s in required)
  report={'archive_sha256':sha(archive),'archive_bytes':archive.stat().st_size,'manifest_files_verified':len(manifest),'exact_compact_ids':True,'safe_regular_members_only':True,'v2_marker_only':"'drive_restore_complete.json'" not in source,'own_png_sha_preflight':True,'offline_pinned_weight_sha':True,'memory_gate':{'required_free_gib':config['required_free_gib'],'allocator_cap_gib':config['allocator_cap_gib']},'fair_rng_note':config['matched_head_init'],'disk_gate_implemented':'disk_usage' in source,'temporary_tree_removed_on_exit':True}
 Path('reports/single19_giant_package_independent_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
if __name__=='__main__':main()
