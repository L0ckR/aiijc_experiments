"""HPR geometric feasibility probe; point visibility is not a defect label."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='2'
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull


def visible_indices(points, camera, radius):
    relative = np.asarray(points,float)-np.asarray(camera,float)
    norm = np.linalg.norm(relative,axis=1)
    if relative.ndim != 2 or relative.shape[1] != 3 or not np.isfinite(relative).all() or (norm<=1e-12).any() or radius<=norm.max():
        raise ValueError('Finite noncamera points and enclosing flipping sphere required')
    flipped=relative*(2*radius/norm[:,None]-1)
    hull=ConvexHull(np.vstack([flipped,np.zeros((1,3))]))
    return hull.vertices[hull.vertices<len(relative)]


def measure(points):
    center=(points.min(0)+points.max(0))/2
    extent=np.ptp(points,axis=0).max()
    if extent<=1e-12: raise ValueError('Degenerate point extent')
    points=(points-center)/extent
    cameras=np.vstack([np.eye(3),-np.eye(3)])*3
    result={}
    for radius in [10.,100.]:
        masks=np.zeros((6,len(points)),bool)
        for i,camera in enumerate(cameras):masks[i,visible_indices(points,camera,radius)]=True
        coverage=masks.mean(1);count=masks.sum(0)
        prefix=f'hpr_r{int(radius)}'
        result.update({prefix+'_visible_min':float(coverage.min()),prefix+'_visible_max':float(coverage.max()),prefix+'_visible_std':float(coverage.std()),prefix+'_unseen_fraction':float((count==0).mean()),prefix+'_only_one_view_fraction':float((count==1).mean()),prefix+'_opposite_gap':float(np.abs(coverage[:3]-coverage[3:]).max())})
    return result


def main():
    out=Path('experiments/geometry/reports/20260907_hpr_visibility_probe_r01')
    if (out/'results.json').exists():raise FileExistsError('Immutable completed run')
    folds=pd.read_csv('experiments/baseline_and_other/models/models/folds.csv').set_index('item_id')
    eligible=folds.index[folds.fold!=0].tolist()
    ids=sorted(eligible,key=lambda x:hashlib.sha256(x.encode()).hexdigest())[:48]
    rows=[];failures=[];started=time.monotonic()
    for item in ids:
        path=Path('data/AIC_data/train')/(item+'.npz')
        try:
            with np.load(path,allow_pickle=False) as mesh:
                vertices=mesh['vertices'];faces=mesh['faces'];rng=np.random.default_rng(42)
                # Area-weighted surface sampling; no mesh simplification or repair.
                area=np.zeros(len(faces))
                for start in range(0,len(faces),50000):
                    tri=vertices[faces[start:start+50000]]
                    area[start:start+len(tri)]=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
                if not np.isfinite(area).all() or area.sum()<=0:raise ValueError('Invalid triangle areas')
                chosen=rng.choice(len(faces),512,replace=True,p=area/area.sum());tri=vertices[faces[chosen]]
                uv=rng.random((512,2));a=np.sqrt(uv[:,0]);points=(1-a[:,None])*tri[:,0]+(a*(1-uv[:,1]))[:,None]*tri[:,1]+(a*uv[:,1])[:,None]*tri[:,2]
                rows.append({'item_id':item,'fold':int(folds.loc[item,'fold']),**measure(points)})
        except (ValueError,KeyError,OSError) as exc:failures.append({'item_id':item,'error':type(exc).__name__})
        print(f'processed={len(rows)+len(failures)}/{len(ids)}',flush=True)
    pd.DataFrame(rows).to_csv(out/'features.csv',index=False)
    # Labels read only after fixed feature extraction, for descriptive summaries.
    labels=pd.read_csv('data/AIC_data/train.csv').set_index('item_id');frame=pd.DataFrame(rows).set_index('item_id')
    groups={}
    for target in ['partial','scale','open']:
        y=labels.loc[frame.index,'OUTPUT:'+target].to_numpy()
        means={}
        for name,mask in [('positive_means',y==1),('negative_means',y==0)]:
            means[name]=frame.loc[mask].drop(columns='fold').mean().to_dict() if mask.any() else {c:None for c in frame if c!='fold'}
        groups[target]={'positive_rows':int(y.sum()),'negative_rows':int((y==0).sum()),**means}
    result={'status':'completed','attempted_rows':len(ids),'completed_rows':len(rows),'failures':failures,'seconds':time.monotonic()-started,'groups_descriptive':groups,'labels_used_for_extraction':False,'fold0_rows':0,'source':'https://www.weizmann.ac.il/math/ronen/sites/math.ronen/files/uploads/katz_tal_basri_-_direct_visibility_of_point_sets.pdf','limitations':'512 area-sampled surface points and6axis synthetic cameras, not exact triangle visibility or actual render-camera reconstruction. Radius sensitivity retained; rawcamera scale erased by normalization. Rare-label counts small. No F1 or generalization claim.'}
    (out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__': main()
