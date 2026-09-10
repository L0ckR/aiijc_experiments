import importlib.util
from pathlib import Path
import numpy as np
P=Path(__file__).with_name('audit.py');S=importlib.util.spec_from_file_location('audit',P);A=importlib.util.module_from_spec(S);S.loader.exec_module(A)
def test_temperature_two_and_manual_metric():
 p=np.array([[.2,.5,.8]],np.float64);got=A.teacher_t2(p);expected=(1/(1+np.exp(-np.log(p/(1-p))/2))).astype(np.float32);assert np.array_equal(got,expected)
 y=np.zeros((4,11),np.int8);y[:,0]=[0,1,1,0];y[:,10]=[0,1,1,0];b=y.copy();score,*_=A.manual(y,b);assert score['quality_f1']==1 and score['artefacts_f1']==1 and score['score']==20
def test_stratified_bootstrap_zero():
 y=np.zeros((6,11),np.int8);y[:,0]=1;fold=np.repeat(np.arange(3),2).astype(np.int8);z=y.copy();r=A.bootstrap(y,z,z,fold,20,7);assert r['mean']==0 and r['ci95']==[0,0]
