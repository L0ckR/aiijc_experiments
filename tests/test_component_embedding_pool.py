import numpy as np
from scripts.probe_component_embeddings import matched_tokens

def test_empty_views_and_slots_never_average():
 w=np.ones((6,1536),np.float32);g=np.zeros((9,6,1536),np.float32);g[0,0]=3;g[0,1:]=999;o=np.zeros((9,6));o[0,0]=.2;valid=np.ones(9,bool)
 a,b,weights,mask=matched_tokens(w,g,o,valid)
 assert mask.sum()==1 and (a[0]==1).all() and (b[0]==3).all() and not b[1:].any() and weights[0,0]==1

def test_identical_content_and_view_permutation():
 rng=np.random.default_rng(3);w=rng.normal(size=(6,1536)).astype(np.float32);g=np.broadcast_to(w,(9,6,1536)).copy();o=rng.uniform(size=(9,6));valid=np.ones(9,bool)
 a,b,_,_=matched_tokens(w,g,o,valid);assert np.array_equal(a,b)
 p=np.array([3,0,5,1,2,4]);aa,bb,_,_=matched_tokens(w[p],g[:,p],o[:,p],valid);np.testing.assert_allclose(a,aa,atol=1e-6);np.testing.assert_allclose(b,bb,atol=1e-6)
