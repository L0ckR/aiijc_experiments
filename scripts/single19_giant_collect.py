"""Inert by default; explicit read-only collection or offline independent audit."""
import argparse,hashlib,json,os,re,subprocess,sys,tempfile
from pathlib import Path
MODELS=('so400m','giant');SEEDS=(42,43)
SMALL=('results.json','decision.json','paired_ci.json','provenance.json','so400m_smoke.json','giant_smoke.json')+tuple(f'{m}_{s}.npz' for m in MODELS for s in SEEDS)
ADAPTERS=tuple(f'{m}_{s}_adapter.pt' for m in MODELS for s in SEEDS)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def validate_manifest(manifest,package):
    if manifest.get('complete') is not True or manifest.get('package_manifest_sha256')!=sha(Path(package)/'manifest.json'):raise ValueError('Incomplete or foreign artifact manifest')
    if manifest.get('source_sha256')!=sha(Path(package)/'scripts/single19_giant_compact.py') or manifest.get('package_archive_sha256')!=sha(Path(str(package)+'.tar.gz')):raise ValueError('Source/archive identity mismatch')
    files=manifest['files']
    if set(SMALL+ADAPTERS)!=set(files):raise ValueError('Missing or unexpected artifacts')
    for name,r in files.items():
        if Path(name).name!=name or name in ('.','..') or '\\' in name or not re.fullmatch('[0-9a-f]{64}',r['sha256']) or not isinstance(r['bytes'],int) or r['bytes']<=0:raise ValueError('Invalid artifact record')
    return files

def audit(root,package):
    import numpy as np
    from sklearn.metrics import average_precision_score
    from src.metrics import optimize_quality_blend,enforce_quality_consistency,competition_score
    root,package=Path(root),Path(package);manifest=json.loads((root/'artifacts_manifest.json').read_text());files=validate_manifest(manifest,package)
    for name in SMALL:
        p=root/name
        if p.stat().st_size!=files[name]['bytes'] or sha(p)!=files[name]['sha256']:raise ValueError('Collected artifact checksum mismatch')
    if json.loads((root/'status.json').read_text()).get('stage')!='complete':raise ValueError('Job is not complete')
    # Validate the reference package itself rather than trusting unverified arrays.
    for name,digest in json.loads((package/'manifest.json').read_text())['sha256'].items():
        p=package/name
        if not p.resolve().is_relative_to(package.resolve()) or sha(p)!=digest:raise ValueError('Reference package mismatch')
    d=np.load(package/'data.npz',allow_pickle=False);ids=d['ids'];truth=d['y'];folds=d['folds']
    cfg=json.loads((package/'config.json').read_text());expected=sum([cfg['parts'][k] for k in ('train','calibration','screen')],[])
    if ids.tolist()!=expected or len(ids)!=3074 or len(set(ids.tolist()))!=3074 or cfg['lengths']!=[1553,500,1021] or not (folds[:1553]==2).all() or not (folds[1553:]==1).all():raise ValueError('Reference split mismatch')
    provenance=json.loads((root/'provenance.json').read_text())
    if provenance.get('package_manifest_sha256')!=manifest['package_manifest_sha256'] or provenance.get('config')!=cfg:raise ValueError('Provenance mismatch')
    for model in MODELS:
        smoke=json.loads((root/(model+'_smoke.json')).read_text())
        if smoke.get('smoke_updates_and_frozen_invariance') is not True or smoke.get('steps')!=2 or not 0<smoke.get('peak_bytes',0)<=cfg['allocator_cap_gib']*2**30:raise ValueError('Smoke proof missing')
    y=truth[2053:];rows=[];pred={} 
    for m in MODELS:
        for seed in SEEDS:
            p=np.load(root/f'{m}_{seed}.npz',allow_pickle=False)
            if not np.array_equal(p['ids'],ids[1553:]) or not np.array_equal(p['labels'],truth[1553:]):raise ValueError('Prediction IDs/labels mismatch')
            probs=p['probabilities']
            if probs.shape!=(1521,11) or not np.isfinite(probs).all() or (probs<0).any() or (probs>1).any():raise ValueError('Invalid probabilities')
            a,r,t,_=optimize_quality_blend(truth[1553:2053],probs[:500])
            if abs(a-float(p['quality_alpha']))>1e-12 or r!=str(p['quality_rule']) or not np.allclose(t,p['thresholds'],rtol=0,atol=1e-7):raise ValueError('Calibration-only decisions mismatch')
            pred[m,seed]=enforce_quality_consistency(probs[500:],a,r)>=t
            rows.append({'model':m,'seed':seed,'metrics':competition_score(y,pred[m,seed]),'quality_ap':float(average_precision_score(y[:,-1],probs[500:,-1])),'defects_weighted_ap':float(average_precision_score(y[:,:-1],probs[500:,:-1],average='weighted'))})
    def row(m,s):return next(r for r in rows if r['model']==m and r['seed']==s)
    delta=[row('giant',s)['metrics']['score']-row('so400m',s)['metrics']['score'] for s in SEEDS]
    ap=float(np.mean([row('giant',s)['quality_ap']-row('so400m',s)['quality_ap'] for s in SEEDS]));rng=np.random.default_rng(20260906);boots=[]
    for _ in range(200):
        ix=rng.integers(0,len(y),len(y));boots.append(float(np.mean([competition_score(y[ix],pred['giant',s][ix])['score']-competition_score(y[ix],pred['so400m',s][ix])['score'] for s in SEEDS])))
    ci=np.quantile(boots,[.025,.975]).tolist();advance=bool(np.mean(delta)>=.15 and min(delta)>0 and ap>=0)
    remote=json.loads((root/'results.json').read_text());decision=json.loads((root/'decision.json').read_text());paired=json.loads((root/'paired_ci.json').read_text())
    if len(remote)!=4 or len({(r['model'],r['seed']) for r in remote})!=4:raise ValueError('Duplicate/missing remote runs')
    for r in remote:
        ours=row(r['model'],r['seed'])
        if any(abs(ours['metrics'][k]-v)>1e-8 for k,v in r['metrics'].items()) or abs(ours['quality_ap']-r['quality_ap'])>1e-8:raise ValueError('Remote metric mismatch')
    if decision['advance']!=advance or not np.allclose(decision['score_deltas'],delta,atol=1e-8,rtol=0) or abs(decision['mean_quality_ap_delta']-ap)>1e-8 or not np.allclose(paired['percentile_95'],ci,atol=1e-8,rtol=0):raise ValueError('Remote decision/bootstrap mismatch')
    report={'audit_pass':True,'runs':rows,'score_deltas':delta,'mean_delta':float(np.mean(delta)),'mean_quality_ap_delta':ap,'paired_95':ci,'advance':advance,'adapter_manifest':{name:files[name] for name in ADAPTERS},'adapter_bytes_downloaded':False,'adapter_SHA_independently_verified':False,'note':'Small artifact hashes and metrics verified independently; adapter hashes are remote manifest declarations only. Reused development screen, no LB claim.'}
    (root/'independent_audit.json').write_text(json.dumps(report,indent=2));return report

def collect(args):
    import requests
    from single19_colab_fresh_proxy import resolve_fresh_proxy
    from single19_colab_oof_contents import fetch_small
    import signal
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Collection deadline')))
    signal.alarm(300)
    if args.expected_endpoint_sha256:
        from colab_cli.common import state
        saved=state.store.get(args.session)
        if saved is None or hashlib.sha256(saved.endpoint.encode()).hexdigest()!=args.expected_endpoint_sha256:raise ValueError('Prerequisite assignment identity changed')
    proxy,_=resolve_fresh_proxy(args.session)
    root=Path(args.output)
    if root.exists():raise ValueError('Fresh collection directory required')
    if Path(args.remote).parent!=Path('/content') or not Path(args.remote).name.startswith('single19_'):raise ValueError('Unexpected remote root')
    with requests.Session() as http:
        def get(name,metadata=False):
            r=fetch_small(http,proxy,args.remote+'/'+name,metadata_only=metadata)
            if not r.get('ok'):raise ValueError('Artifact unavailable or transport failure')
            return r
        status=get('status.json')['bytes']
        if json.loads(status).get('stage')!='complete':raise ValueError('Remote job not complete')
        raw=get('artifacts_manifest.json')['bytes'];manifest=json.loads(raw);files=validate_manifest(manifest,args.package)
        root.mkdir();(root/'status.json').write_bytes(status);(root/'artifacts_manifest.json').write_bytes(raw)
        for name in SMALL:
            value=get(name)['bytes']
            if len(value)!=files[name]['bytes'] or hashlib.sha256(value).hexdigest()!=files[name]['sha256']:raise ValueError('Downloaded artifact SHA mismatch')
            (root/name).write_bytes(value)
        adapters={}
        for name in ADAPTERS:
            record=get(name,True)
            if record['size']!=files[name]['bytes']:raise ValueError('Adapter metadata size mismatch')
            adapters[name]={'bytes':record['size'],'declared_sha256':files[name]['sha256'],'body_downloaded':False}
        (root/'adapters_metadata.json').write_text(json.dumps(adapters,indent=2))
        (root/'log_collection.json').write_text(json.dumps({'status_and_training_audits_collected':True,'text_log_collected':False,'note':'Exact14-file result contract has no text log; status/provenance/per-run training and smoke JSONs are collected. External supervisor logs are outside this contract.'},indent=2))
        last=get('status.json')['bytes']
        if json.loads(last).get('stage')!='complete' or get('artifacts_manifest.json')['bytes']!=raw:raise ValueError('Artifacts changed during collection')
    completed=subprocess.run([str(Path('.venv/bin/python').absolute()),str(Path(__file__).absolute()),'--audit','--output',str(root),'--package',args.package],capture_output=True,timeout=120)
    if completed.returncode:raise ValueError('Offline independent audit failed')
    return {'collected':True,'audit_pass':True,'output':str(root),'adapter_bytes_downloaded':False}

def main():
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group();g.add_argument('--collect',action='store_true');g.add_argument('--audit',action='store_true');p.add_argument('--session');p.add_argument('--expected-endpoint-sha256');p.add_argument('--remote',default='/content/single19_giant_compact_result');p.add_argument('--output',default='reports/single19_giant_collected');p.add_argument('--package',default='reports/single19_giant_compact_package');a=p.parse_args()
    if not(a.collect or a.audit):print(json.dumps({'inert':True,'requires':'explicit --collect or offline --audit'}));return
    if a.collect and not a.session:p.error('--session required for collection')
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='2'
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    try:print(json.dumps(collect(a) if a.collect else audit(a.output,a.package)),flush=True)
    except Exception as e:print(json.dumps({'audit_pass':False,'error_type':type(e).__name__}),flush=True);raise SystemExit(2)
if __name__=='__main__':main()
