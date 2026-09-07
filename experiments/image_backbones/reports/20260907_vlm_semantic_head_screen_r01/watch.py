"""Bounded sentinel watcher; launches only fully validated fixed-screen cache."""
import json,subprocess,sys,time
from pathlib import Path
from datetime import datetime,timezone
root=Path.cwd();out=Path(__file__).resolve().parent;cache=root/'data/qwen2_vl_semantic_screen_r01';deadline=time.monotonic()+900
status=out/'watch_status.json'
def record(state,**extra):status.write_text(json.dumps({'state':state,'checked_at':datetime.now(timezone.utc).isoformat(),**extra},indent=2)+'\n')
record('waiting',deadline_seconds=900)
while not (cache/'complete.json').exists():
 if time.monotonic()>deadline:record('deadline_no_launch');raise SystemExit(2)
 time.sleep(10)
cmd=[str(root/'.venv/bin/python'),str(out/'train.py'),'--cache',str(cache),'--output',str(out),'--models',str(root/'experiments/image_backbones/models'/out.name)]
(out/'command.txt').write_text(' '.join(cmd)+'\n')
p=out/'experiment.json';card=json.loads(p.read_text());card.update(state='active',execution_status='running');card['provenance']['command']=cmd;card['provenance'].pop('command_note',None);p.write_text(json.dumps(card,indent=2)+'\n');record('training',command=cmd)
with (out/'train.log').open('w') as log:result=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=300)
record('process_completed' if result.returncode==0 else 'failed',returncode=result.returncode)
card=json.loads(p.read_text());card.update(state='historical',execution_status='completed' if result.returncode==0 else 'failed');card['artifacts']['log']=str((out/'train.log').relative_to(root));card['artifacts']['watch_status']=str(status.relative_to(root));p.write_text(json.dumps(card,indent=2)+'\n')
raise SystemExit(result.returncode)
