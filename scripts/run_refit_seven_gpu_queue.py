"""Sequential full-refit GPU lane; every model must pass its complete test replay."""
import argparse,hashlib,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,value):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(p)
def main(config_path):
    cfg=json.loads(Path(config_path).read_text());digest=sha(config_path);report=Path(cfg['report']);state=dict(status='running',pid=os.getpid(),config_sha256=digest,jobs=[],started_unix=time.time())
    write(report/'gpu_queue_status.json',state)
    for spec in cfg['gpu_jobs']:
        if sha(config_path)!=digest or sha(spec['path'])!=spec['sha256']:raise ValueError('GPU lane/job changed')
        job=json.loads(Path(spec['path']).read_text());entry=dict(id=job['id'],source=job['source'],state='training',started_unix=time.time());state['jobs'].append(entry)
        for phase,command in [('train',[sys.executable,'-u',cfg['gpu_runner'],'--config',config_path,'--job',spec['path']]),('replay',[sys.executable,'-u',cfg['gpu_replayer'],'--config',config_path,'--job',spec['path'],'--output',str(report/'independent_audits'/job['id']),'--limit','669','--atol','0.000001'])]:
            log=report/(job['id']+'_'+phase+'.log')
            with log.open('x') as f:
                process=subprocess.Popen(command,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
                entry.update(state=phase,pid=process.pid,command=command,log=str(log));write(report/'gpu_queue_status.json',state)
                code=process.wait()
            if code:entry.update(state='failed',exit_code=code);state['status']='failed';write(report/'gpu_queue_status.json',state);raise RuntimeError(f'{job["id"]} {phase} exit{code}')
            if phase=='replay':
                p=report/'independent_audits'/job['id']/'replay.json';r=json.loads(p.read_text())
                if r.get('passed') is not True or r['raw_max_abs']>1e-6 or len(r['item_id'])!=669:raise ValueError('Replay did not pass strict full-test gate')
                entry['replay_sha256']=sha(p)
        entry.update(state='completed',completed_unix=time.time(),fit_report_sha256=sha(Path(job['output_dir'])/'fit_report.json'));write(report/'gpu_queue_status.json',state)
    state.update(status='completed',completed_unix=time.time());write(report/'gpu_queue_status.json',state)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);args=ap.parse_args()
    try:main(args.config)
    except Exception as error:
        cfg=json.loads(Path(args.config).read_text());path=Path(cfg['report'])/'gpu_queue_status.json'
        state=json.loads(path.read_text()) if path.exists() else {}
        state.update(status='failed',error=str(error),failed_unix=time.time());write(path,state)
        raise
