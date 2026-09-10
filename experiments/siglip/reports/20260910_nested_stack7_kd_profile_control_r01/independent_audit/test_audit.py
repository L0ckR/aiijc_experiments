import importlib.util
from pathlib import Path
import numpy as np
P=Path(__file__).with_name('audit.py');S=importlib.util.spec_from_file_location('audit',P);A=importlib.util.module_from_spec(S);S.loader.exec_module(A)
def test_manual_and_stratified_zero():
 y=np.zeros((6,11),np.int8);y[:,0]=1;y[:,10]=1;b=y.copy();s,*_=A.manual(y,b);assert s['score']==20
 fold=np.repeat(np.arange(3),2).astype(np.int8);r=A.bootstrap(y,b,b,fold,20,9);assert r['mean']==0 and r['ci95']==[0,0]
