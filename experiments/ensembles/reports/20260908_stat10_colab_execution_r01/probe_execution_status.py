import json,os
from pathlib import Path
root=Path('/content/audit_stat10_replay_r01')
for f in ['execution_status.json','result/status.json']:
 p=root/f
 print(json.dumps({'file':f,'state':json.loads(p.read_text()) if p.exists() else None}))
for name in ['execute_replay.log','inference.log']:
 p=root/name
 if p.exists():
  lines=p.read_text().splitlines()
  print(json.dumps({'log':name,'last_lines':lines[-10:]}))
