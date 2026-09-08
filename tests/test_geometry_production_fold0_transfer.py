import numpy as np
import pandas as pd
import torch

from scripts.geometry_production_fold0_transfer import crossfit_v2, load_csv, sha, validate_new_package
from src.config import TARGET_COLUMNS


def test_separate_blocks_are_preserved():
    rng=np.random.default_rng(4); y=rng.integers(0,2,(60,11),dtype=np.int8); q=rng.random((60,11)); d=rng.random((60,10))
    splits=[(np.r_[0:40],np.r_[40:60]),(np.r_[20:60],np.r_[0:20]),(np.r_[0:20,40:60],np.r_[20:40])]
    base,_=crossfit_v2(y,q,d,splits); changed_q,_=crossfit_v2(y,.9*q+.1*rng.random((60,11)),d,splits)
    changed_d,_=crossfit_v2(y,q,.9*d+.1*rng.random((60,10)),splits)
    assert np.array_equal(base[:,:10],changed_q[:,:10])
    assert np.array_equal(base[:,-1],changed_d[:,-1])


def test_package_rejects_fold0_training_overlap(tmp_path):
    class Z:
        files=["item_id","fold","geom2_oof_42","geom2_oof_43","zero_oof_42","zero_oof_43"]
        def __init__(self):
            self.x={"item_id":np.array([str(i) for i in range(8964)]),"fold":np.repeat([0,1,2],[3003,2965,2996])}
            self.x.update({k:np.full((8964,11),.5) for k in self.files[2:]})
        def __getitem__(self,k): return self.x[k]
    z=Z(); meta={"runs":[]}
    for arm in ("geom2","zero"):
        for seed in (42,43):
            path=tmp_path/f"{arm}_{seed}.pt"; torch.save({"arm":arm,"seed":seed,"held_fold":0,"training_folds":[0,2],"training_ids":[str(i) for i in range(3003,8964)]},path)
            meta["runs"].append({"arm":arm,"seed":seed,"fold":0,"training_rows":5961,"prediction_rows":3003,"checkpoint":str(path),"checkpoint_sha256":sha(path)})
    try: validate_new_package(z,np.array([str(i) for i in range(3003)]),{str(i):int(z["fold"][i]) for i in range(8964)},meta)
    except ValueError as e: assert "fold mismatch" in str(e) or "overlap" in str(e)
    else: raise AssertionError("overlap accepted")


def test_csv_probability_loading_is_float64_and_id_aligned(tmp_path):
    ids=np.array(["b","a"]); values=np.array([[.12345678901234566]*11,[.9876543210987654]*11],np.float64)
    frame=pd.DataFrame(values,columns=["p_"+c for c in TARGET_COLUMNS]); frame.insert(0,"item_id",ids)
    path=tmp_path/"p.csv"; frame.to_csv(path,index=False,float_format="%.17g")
    loaded=load_csv(path,["a","b"],round_trip=True)
    assert loaded.dtype == np.float64
    assert np.array_equal(loaded,values[[1,0]])
