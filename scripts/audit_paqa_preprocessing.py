"""Independent CPU audit of local 3D-PAQA preprocessing against pinned QT."""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src import paqa_features as local

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load_utils(path):
    p=Path(path)/"qt/data/utils.py";spec=importlib.util.spec_from_file_location("pinned_qt_utils",p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m,p
def expect_reject(vertices,faces,name):
    try: local._require_mesh(vertices,faces,name); local._sample_surface(np.asarray(vertices,np.float32),np.asarray(faces,np.int64),32,np.random.RandomState(1),name)
    except local.PAQAInputError:return True
    return False
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--config",required=True,help="3D-PAQA runtime resource config JSON");a=ap.parse_args()
    cp=Path(a.config);c=json.loads(cp.read_text());qt,up=load_utils(c["upstream_path"]);out=Path(c["output"])
    rng=np.random.RandomState(808);coord=rng.normal(size=(4000,3)).astype(np.float32);color=np.full((4000,3),255,np.float32);normal=rng.normal(size=(4000,3)).astype(np.float32);normal/=np.linalg.norm(normal,axis=1,keepdims=True);metal=np.ones(4000,np.float32);rough=np.ones(4000,np.float32)
    d={"coord":coord.copy(),"color":color.copy(),"normal":normal.copy(),"metallic":metal.copy(),"roughness":rough.copy()}
    d=qt.feat_normalize(qt.pc_normalize(d)); lc,lcol,lm,lr=local._normalize_like_qt(coord,color,metal,rough,"audit")
    normalize_exact=all(np.array_equal(x,y) for x,y in ((d["coord"],lc),(d["color"],lcol),(d["metallic"],lm),(d["roughness"],lr)))
    seed=919;np.random.seed(seed); grid=qt.GridSample(grid_size=.02,hash_type="fnv",mode="train",return_grid_coord=True)(d);grid=qt.shuffle_point(grid)
    ours=local._grid_sample_and_shuffle(lc,lcol,normal,lm,lr,np.random.RandomState(seed),"audit")
    # Explicit feature order avoids relying on upstream dictionary iteration.
    upstream_feat=np.concatenate([grid["coord"],grid["color"],grid["normal"],grid["metallic"][:,None],grid["roughness"][:,None]],1).astype(np.float32)
    grid_exact=np.array_equal(grid["coord"],ours[0]) and np.array_equal(grid["grid_coord"],ours[1]) and np.array_equal(upstream_feat,ours[2])
    # Two triangles with area ratio 1:4. Compare face occupancy and within-triangle first moments.
    v=np.array([[0,0,0],[1,0,0],[0,1,0],[10,0,0],[14,0,0],[10,2,0]],np.float32);f=np.array([[0,1,2],[3,4,5]],np.int64);n=200000
    pts,_=local._sample_surface(v,f,n,np.random.RandomState(77),"distribution");local_large=pts[:,0]>5
    import trimesh
    np.random.seed(77);tm=trimesh.Trimesh(vertices=v,faces=f,process=False);ref,fi=trimesh.sample.sample_surface(tm,n)
    expected=8/9;freq_local=float(local_large.mean());freq_ref=float((fi==1).mean())
    sampling_equivalent=abs(freq_local-expected)<.005 and abs(freq_ref-expected)<.005 and abs(freq_local-freq_ref)<.005
    guards={
      "nonfinite":expect_reject([[0,0,0],[1,0,0],[np.nan,1,0]],f[:1],"nonfinite"),
      "zero_area":expect_reject([[0,0,0],[1,0,0],[2,0,0]],[[0,1,2]],"zero_area"),
      "huge_overflow":expect_reject([[0,0,0],[1e38,0,0],[0,1e38,0]],[[0,1,2]],"huge"),
      "out_of_bounds":expect_reject([[0,0,0],[1,0,0],[0,1,0]],[[0,1,3]],"oob")}
    passed=normalize_exact and grid_exact and sampling_equivalent and all(guards.values())
    result={"status":"PASS" if passed else "FAIL","normalization_byte_exact":normalize_exact,"grid_fnv_selection_shuffle_byte_exact_same_cloud_rng":grid_exact,"surface_sampling_distribution":{"criterion":"two disjoint triangles, area ratio 1:8; each empirical large-face probability within .005 of 8/9 and one another","n":n,"local_probability":freq_local,"trimesh_probability":freq_ref,"pass":sampling_equivalent,"note":"Equivalent distribution is required; pointwise identity is neither expected nor required."},"pathological_mesh_rejection":guards,"source_sha256":{"config":sha(cp),"local":sha(Path(local.__file__)),"pinned_qt_utils":sha(up),"audit_runner":sha(__file__)},"limitations":["This tests untextured NPZ defaults and does not validate UV/material extraction.","Distribution equivalence is a statistical contract check, not byte identity of sampled points."]}
    out.mkdir(parents=True,exist_ok=True);(out/"preprocessing_audit.json").write_text(json.dumps(result,indent=2)+"\n")
    if not passed:raise SystemExit("preprocessing audit failed")
if __name__=="__main__":main()
