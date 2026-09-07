import sys,json,time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path.cwd()))
from fast_voxel import voxelize
from src.paths import build_file_index,resolve_split_dir
from src.single19_trellis_voxel import voxelize_surface
root=Path.cwd();index=build_file_index(resolve_split_dir(root/'data/AIC_data','train'),'.npz')
manifest=json.loads((root/'reports/single19_trellis_voxel_feasibility/manifest.json').read_text());rows=[]
for row in manifest['records']:
 item=row['item_id'];t=time.perf_counter()
 with np.load(index[item]) as d:out,covered=voxelize(d['vertices'],d['faces'])
 sec=time.perf_counter()-t
 with np.load(root/'reports/single19_trellis_voxel_feasibility/voxels'/f'{item}.npz') as d:equal=np.array_equal(out,d['occupancy'])
 rows.append({'item_id':item,'seconds':sec,'equal':equal,'covered':covered,'reference_covered':row['covered_nondegenerate_faces']})
 assert equal and covered==row['covered_nondegenerate_faces'],rows[-1]
# Distinguishing fixtures: open triangle, shared boundary tetrahedron, degenerate face.
for v,f in [(np.array([[0.,0,0],[1,0,0],[0,1,0]]),np.array([[0,1,2]])),(np.array([[0.,0,0],[1,0,0],[0,1,0],[0,0,1]]),np.array([[0,1,2],[0,1,3],[0,2,3],[1,2,3],[0,0,0]]))]:
 a,c=voxelize(v,f);b,m=voxelize_surface(v,f);assert np.array_equal(a,b);assert c==m['covered_nondegenerate_faces']
result={'passed32':len(rows),'all_equal':all(x['equal'] for x in rows),'seconds_total':sum(x['seconds'] for x in rows),'fixtures':2,'rows':rows}
Path(__file__).with_name('voxel_validation.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='rows'}))
