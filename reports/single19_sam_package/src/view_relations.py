"""Label-free pairwise similarities between cached six-view descriptors."""
import numpy as np

def view_relations(views):
    if views.ndim!=3 or views.shape[1]!=6 or views.shape[2]%2:
        raise ValueError('Expected six views and two descriptor halves')
    if not np.isfinite(views).all():raise ValueError('Nonfinite descriptors')
    upper=np.triu_indices(6,1);features=[]
    for part in np.split(views,2,axis=2):
        norms=np.linalg.norm(part,axis=2)
        unit=part/np.maximum(norms[...,None],1e-8)
        gram=unit@unit.transpose(0,2,1)
        features.extend([gram[:,upper[0],upper[1]],np.log1p(norms)])
    return np.concatenate(features,axis=1).astype(np.float32)
