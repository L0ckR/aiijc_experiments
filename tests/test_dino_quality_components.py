import numpy as np
from scripts.diagnose_dino_quality_components import factorial_quality
from src.block_calibration_v2 import apply_block_calibration_v2,SCHEMA,VERSION
from src.config import TARGET_COLUMNS

def recipe(alpha,rule,t):
    return dict(schema=SCHEMA,version=VERSION,target_columns=TARGET_COLUMNS,quality=dict(alpha=alpha,rule=rule,threshold=t),defects=dict(thresholds=[.5]*10))
def test_exact_reconstruction_and_threshold_independence():
    rng=np.random.default_rng(42);p0=rng.uniform(size=(9,11)).astype(np.float32);p1=rng.uniform(size=(9,11)).astype(np.float32)
    r0=recipe(.95,'product',.3);r1=recipe(.4,'max',.2);cf=factorial_quality(p0,p1,r0,r1)
    assert len(cf)==16
    for key,p,r in [('0000',p0,r0),('1111',p1,r1)]:assert np.array_equal(cf[key][2],apply_block_calibration_v2(p,p[:,:10],r)[:,-1])
    r1['defects']['thresholds']=[.01]*10
    again=factorial_quality(p0,p1,r0,r1)
    for k in cf:
        for a,b in zip(cf[k],again[k]):assert np.array_equal(a,b)
def test_alpha_endpoints():
    p0=np.full((2,11),.2,np.float32);p1=np.full((2,11),.8,np.float32)
    cf=factorial_quality(p0,p1,recipe(1.,'product',.5),recipe(1.,'max',.5))
    assert np.array_equal(cf['0000'][0],p0[:,-1].astype(float))
    assert np.array_equal(cf['0100'][0],cf['0000'][0])
    assert np.all(cf['1000'][2]==1)
