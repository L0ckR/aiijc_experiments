import numpy as np
from scripts.build_refit_seven_meta import fit_meta, predict_meta, load_source_package
from src.block_calibration_v2 import fit_block_calibration_v2, apply_block_calibration_v2
from src.nested_seven_contract import SOURCES

def test_meta_shapes_and_probabilities(tmp_path):
    rng=np.random.default_rng(4); x=rng.uniform(.01,.99,(30,11,7)); y=rng.integers(0,2,(30,11),dtype=np.int8)
    m=fit_meta(x,y,42); p=predict_meta(m,x[:3])
    assert p.shape==(3,11) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all()

def test_source_alignment_is_fail_closed(tmp_path):
    p=tmp_path/'p.npz'; keys=list(SOURCES)
    np.savez(p,item_id=np.array(['b','a']),**{k:np.full((2,11),.5) for k in keys})
    try: load_source_package(p,'item_id',keys,['a','b'])
    except ValueError: pass
    else: raise AssertionError('misordered IDs accepted')

def test_v2_recipe_preserves_float64_boundary_cut():
    y=np.zeros((2,11),dtype=np.int8); y[1,0]=1
    q=np.full((2,11),.5,dtype=np.float64)
    d=np.full((2,10),.2,dtype=np.float64); d[:,0]=[.9994,.9996]
    recipe=fit_block_calibration_v2(y,q,d)
    assert .9994 < recipe['defects']['thresholds'][0] <= .9996
    assert np.array_equal(apply_block_calibration_v2(q,d,recipe)[:,0],[0,1])
