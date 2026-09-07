"""Build one mandatory CPU point cache from the prepared compact manifest."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.single19_openshape_cache import build_cache,digest,verify_cache
from src.paths import build_file_index,resolve_split_dir

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--package',default='reports/single19_openshape_package');ap.add_argument('--base',default='data/single19_openshape_points');ap.add_argument('--data',default='data/AIC_data');args=ap.parse_args()
 package=Path(args.package);config=json.loads((package/'config.json').read_text());ids=sum([config['parts'][p] for p in ['train','calibration','screen']],[])
 sampler_sha=digest('src/single19_openshape_gate.py')
 if sampler_sha!=digest(package/'src/single19_openshape_gate.py'):raise ValueError('Packaged sampler mismatch')
 paths=build_file_index(resolve_split_dir(Path(args.data),'train'),'.npz');out,result=build_cache(args.base,ids,paths,config['npz_sha256'],sampler_sha)
 verify_cache(out,ids,config['npz_sha256'],sampler_sha)
 Path('reports/single19_openshape_point_cache.json').write_text(json.dumps({'path':str(out.resolve()),'complete_manifest_sha256':digest(out/'complete.json'),'content_key':result['content_key'],'seconds':result['seconds'],'peak_rss_mib':result['peak_rss_mib'],'points_bytes':result['points_bytes'],'rows':len(ids),'verified_all_rows':True},indent=2));print('CACHE_COMPLETE',out,flush=True)
if __name__=='__main__':main()
