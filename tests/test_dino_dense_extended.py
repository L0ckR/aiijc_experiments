import numpy as np,pandas as pd
from scripts.evaluate_dino_dense_depth_extended import splice,transform_geometry

def test_splices_preserve_final_quality_and_other_labels():
 b=np.zeros((3,11),np.int8);b[:,-1]=[1,0,1];c=np.ones((3,11),np.int8);c[:,-1]=1-b[:,-1]
 d=splice(b,c,list(range(10)));assert np.array_equal(d[:,-1],b[:,-1]) and (d[:,:10]==1).all()
 d=splice(b,c,[6,7]);assert np.array_equal(d[:,[0,1,2,3,4,5,8,9,10]],b[:,[0,1,2,3,4,5,8,9,10]]) and (d[:,[6,7]]==1).all()

def test_saved_scaler_only_and_order():
 cols=[str(i) for i in range(766)];f=pd.DataFrame(np.full((2,766),5.),index=['a','b'],columns=cols);f.loc['b','0']=np.nan
 s={'columns':cols,'median':np.full(766,3.),'mean':np.ones(766),'std':np.full(766,2.)}
 got=transform_geometry(f,['b','a'],s);assert got[0,0]==1 and (got[1]==2).all()
 f.loc['a']=1000;again=transform_geometry(f,['b'],s);assert np.array_equal(got[:1],again)
