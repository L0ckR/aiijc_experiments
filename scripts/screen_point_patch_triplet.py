"""Matched pretrained/random/zero local 3D stem probes on the fixed split."""
import argparse,json,subprocess,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np


def validate_cache(path,expected_ids,random_control):
    path=Path(path);meta=json.loads((path/'complete.json').read_text())
    if meta.get('random_control') is not random_control or meta.get('labels_used') is not False:
        raise ValueError('Wrong cache provenance')
    with np.load(path/'features.npz',allow_pickle=False) as data:
        ids=data['ids'].astype(str).tolist();features=data['features']
        if ids!=expected_ids or len(set(ids))!=len(ids):raise ValueError('Wrong fixed split IDs/order')
        if features.shape!=(len(ids),1152) or list(features.shape)!=meta['shape'] or meta['rows']!=len(ids):
            raise ValueError('Incomplete feature shape')
        if not np.isfinite(features).all():raise ValueError('Nonfinite features')
    return meta


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',default='reports/point_patch_triplet')
    ap.add_argument('--components',type=int,default=0)
    args=ap.parse_args();out=Path(args.output)
    manifest=json.loads(Path('reports/feature_screen_v1/manifest.json').read_text())
    ids=sum([manifest['parts'][s]['ids'] for s in ['train','calibration','screen']],[])
    pretrained=Path('data/point_patch_screen');random=Path('data/point_patch_random_screen')
    metadata=[validate_cache(pretrained,ids,False),validate_cache(random,ids,True)]
    if metadata[0]['checkpoint']!=metadata[1]['checkpoint'] or metadata[0]['seed']!=metadata[1]['seed']:
        raise ValueError('Unmatched cache setup')
    if out.exists():raise FileExistsError('Fresh triplet output required')
    out.mkdir(parents=True)
    settings=[('pretrained',pretrained,[]),('random',random,[]),('zero',pretrained,['--zero-spatial'])]
    def run(setting):
        name,cache,extra=setting
        cmd=[sys.executable,'scripts/screen_feature_ideas.py','--cache','data/siglip2_so400m384',
            '--spatial-cache',str(cache),'--spatial-components',str(args.components),'--variants','selected','--output',str(out/name),*extra]
        with (out/f'{name}.log').open('w') as log:
            subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
        return name,json.loads((out/name/'results.json').read_text())
    with ThreadPoolExecutor(max_workers=3) as pool:results=dict(pool.map(run,settings))
    scores={name:{r['seed']:r['metrics']['score'] for r in result['runs']} for name,result in results.items()}
    delta={name:{seed:scores['pretrained'][seed]-scores[name][seed] for seed in [42,43]} for name in ['random','zero']}
    report={'scores':scores,'pretraining_deltas':delta,'components':args.components,
        'original_siglip_baseline':{42:13.625639349275325,43:13.546129700983231},
        'note':'One SigLIP2+local3D-stem head per run. No prediction averaging. The 3D stem is not a full Mamba encoder. Reused development screen; verify any gain on expanded split.'}
    (out/'comparison.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
