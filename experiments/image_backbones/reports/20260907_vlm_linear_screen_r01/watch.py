import time,json,subprocess
from pathlib import Path
p=Path(__file__).resolve().parent;ready=p.parent/'20260907_vlm_semantic_head_screen_r01/results.json';deadline=time.monotonic()+600
while True:
 try:
  if ready.exists() and json.loads(ready.read_text()).get('complete') is True:break
 except json.JSONDecodeError:pass
 if time.monotonic()>deadline:raise TimeoutError('MLP not completed within10min; no launch')
 time.sleep(5)
card=json.loads((p/'experiment.json').read_text());card.update(state='active',execution_status='running');(p/'experiment.json').write_text(json.dumps(card,indent=2)+'\n')
with (p/'train.log').open('w') as log:r=subprocess.run(['.venv/bin/python',str(p/'train.py')],stdout=log,stderr=subprocess.STDOUT,timeout=300)
card=json.loads((p/'experiment.json').read_text());card.update(state='historical',execution_status='completed' if r.returncode==0 else 'failed');card['artifacts']['log']=str(p/'train.log');(p/'experiment.json').write_text(json.dumps(card,indent=2)+'\n');raise SystemExit(r.returncode)
