import json,subprocess,sys,time,zipfile
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.paths import build_file_index,resolve_split_dir
ids=json.loads(Path('data/single19_topology_compact/ids.json').read_text());index=build_file_index(resolve_split_dir(Path('data/AIC_data'),'train'),'.npz');sizes={}
for item in ids:
    with zipfile.ZipFile(index[item]) as a:
        with a.open('faces.npy') as s:
            v=np.lib.format.read_magic(s);reader=np.lib.format.read_array_header_1_0 if v==(1,0) else np.lib.format.read_array_header_2_0
            shape,_,_=reader(s);sizes[item]=shape[0]
Path('reports/single19_topology_compact_face_counts.json').write_text(json.dumps(sizes))
item=max(sizes,key=sizes.get);out=Path('reports/single19_topology_largest.json');start=time.monotonic()
try:
    p=subprocess.run([sys.executable,'scripts/single19_topology_csr_benchmark.py','--worker','--item',item,'--mesh',str(index[item]),'--record',str(out),'--memory-gib','4'],capture_output=True,text=True,timeout=120)
    r=json.loads(out.read_text()) if out.exists() else {'ok':False,'error':'worker_exit_'+str(p.returncode)}
except subprocess.TimeoutExpired:r={'ok':False,'error':'timeout120s'}
r.update(item_id=item,faces=sizes[item],memory_gib=4,timeout_seconds=120,wall_seconds=time.monotonic()-start)
out.write_text(json.dumps(r,indent=2));print(json.dumps(r),flush=True)
