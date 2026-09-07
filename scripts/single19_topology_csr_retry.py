import json,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.paths import build_file_index,resolve_split_dir
out=Path('reports/single19_topology_csr_retry');out.mkdir(exist_ok=False)
base=json.loads(Path('reports/single19_topology_csr/results.json').read_text());index=build_file_index(resolve_split_dir(Path('data/AIC_data'),'train'),'.npz');records=[]
for row in base['records']:
    if row['ok']:records.append(row);continue
    item=row['item_id'];path=out/(item+'.json');begin=time.monotonic()
    try:
        p=subprocess.run([sys.executable,'scripts/single19_topology_csr_benchmark.py','--worker','--item',item,'--mesh',str(index[item]),'--record',str(path)],capture_output=True,text=True,timeout=60)
        r=json.loads(path.read_text()) if path.exists() else {'item_id':item,'ok':False,'error':'worker_exit_'+str(p.returncode)}
    except subprocess.TimeoutExpired:r={'item_id':item,'ok':False,'error':'worker_timeout_60s'}
    r['wall_seconds']=time.monotonic()-begin;records.append(r);print(json.dumps(r),flush=True)
good=[r for r in records if r['ok']]
result={'processed':len(records),'passed':len(good),'records':records,'reference_real_equivalence_examples':base['real_reference_comparisons'],'peak_rss_mib':max(r.get('peak_rss_mib',0) for r in records),'four_worker_compact_estimated_minutes':sum(r['wall_seconds'] for r in records)/128*3074/4/60,'cache_compact_gib':base['compact_cache_gib'],'note':'Previous valid CSR timings reused; only7 rejected IDs retried after limiting quadratic guard to degree>2 groups; no welding.'}
(out/'results.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='records'}),flush=True)
