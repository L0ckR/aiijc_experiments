"""Read-only runtime/transfer/training status; never infer liveness from a PID file."""
import json,os,subprocess
from pathlib import Path

for name in ['full_refit','full_refit_dino']:
    root=Path('/content')/name
    if not root.exists():print(json.dumps({'root':name,'exists':False}));continue
    result={'root':name,'exists':True,'uploaded_chunks':len(list(root.glob('training.part.*')))}
    for filename in ['job_status.json','images_complete.json','result/complete.json']:
        path=root/filename
        if path.exists():result[filename]=json.loads(path.read_text())
    handle=root/'job.pid'
    if handle.exists():
        pid=int(handle.read_text());result['pid']=pid
        try:
            os.kill(pid,0)
            command=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
            result['worker_live']='run_colab_full_refit_job.py' in command
        except (ProcessLookupError,FileNotFoundError):result['worker_live']=False
    log=root/'job.log'
    if log.exists():result['log_tail']=log.read_text(errors='replace').splitlines()[-8:]
    print(json.dumps(result),flush=True)
print(subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.used,memory.free','--format=csv,noheader'],text=True))
