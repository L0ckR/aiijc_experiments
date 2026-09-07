import json,hashlib
from pathlib import Path
import pandas as pd
P=Path(__file__).resolve().parent
c=json.loads((P/'config.json').read_text())
a=pd.read_csv(c['source'],dtype={'item_id':str});b=pd.read_csv(c['best'],dtype={'item_id':str})
assert a.columns.tolist()==b.columns.tolist() and len(a)==len(b)==669 and a.item_id.is_unique and b.item_id.is_unique
b=b.set_index('item_id').loc[a.item_id].reset_index()
q=next(x for x in a if x in ['quality','OUTPUT:quality'])
a[q]=b[q].to_numpy()
assert set(a.iloc[:,1:].to_numpy().ravel())<={0,1}
a.to_csv(c['output'],index=False)
diff=a.iloc[:,1:].to_numpy()!=b.iloc[:,1:].to_numpy()
r=dict(status='completed_local_candidate',rows=len(a),quality_identical_to_best=bool((a[q]==b[q]).all()),changed_cells=int(diff.sum()),changed_objects=int(diff.any(1).sum()),submission_sha256=hashlib.sha256(Path(c['output']).read_bytes()).hexdigest(),source_sha256={k:hashlib.sha256(Path(c[k]).read_bytes()).hexdigest() for k in ['source','best','audit']},leaderboard_score=None,auto_submitted=False,local_effect_source=c['audit'])
(P/'results.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
