"""Train-fitted tabular cleaning; explicitly preserve missingness, never labels."""
import numpy as np
import pandas as pd
from src.stat_features import interactions


class FeatureCleaner:
    def fit(self, frame):
        clean=frame.replace([np.inf,-np.inf],np.nan).astype(float)
        self.columns=[]; self.dropped={}; signatures={}
        for c in clean:
            if clean[c].nunique(dropna=False)<=1:
                self.dropped[c]='constant_on_fit'; continue
            signature=pd.util.hash_pandas_object(clean[c],index=False).values.tobytes()
            if signature in signatures:
                self.dropped[c]='duplicate_of:'+signatures[signature];continue
            signatures[signature]=c;self.columns.append(c)
        if not self.columns:raise ValueError('No nonconstant features')
        return self

    def transform(self, frame):
        return frame[self.columns].replace([np.inf,-np.inf],np.nan).astype(float)


def assemble(root, split):
    base=pd.read_csv(root/f'{split}_features.csv',dtype={'item_id':str}).set_index('item_id')
    base=base.drop(columns=['feature_error'],errors='ignore')
    topology=pd.read_csv(root/f'{split}_topology.csv',dtype={'item_id':str}).set_index('item_id')
    stat=pd.read_csv(root/f'{split}_stat_v1.csv',dtype={'item_id':str}).set_index('item_id')
    if not base.index.is_unique or not topology.index.is_unique or not stat.index.is_unique:
        raise ValueError('Duplicate item IDs')
    if set(base.index)!=set(stat.index) or set(base.index)!=set(topology.index):
        raise ValueError('Feature IDs differ')
    extra=stat.select_dtypes(include=[np.number])
    topo=topology.select_dtypes(include=[np.number])
    groups={'base':list(base.columns),'topology':list(topo.columns)}
    joined=base.join(topo,validate='one_to_one').join(extra,validate='one_to_one')
    ratios=pd.DataFrame(interactions(base),index=base.index)
    joined=joined.join(ratios,validate='one_to_one')
    for prefix in ['tri','local','render','ratio']:
        # New render features only, not existing baseline render statistics.
        source=ratios.columns if prefix=='ratio' else extra.columns
        groups[prefix]=[c for c in source if c.startswith(prefix+'_')]
    return joined,groups,stat


def cleaned_geometry(frame):
    result=frame.copy()
    sampled=result.log_faces>np.log1p(120000)+1e-9
    affected=['boundary_edge_ratio','manifold_edge_ratio','nonmanifold_edge_ratio',
              'euler_over_faces','log_components','largest_component_ratio','unused_vertex_ratio',
              'surface_area','signed_volume_abs','absolute_tetra_volume','surface_compactness',
              'log_edges']+[c for c in result if c.startswith('vertex_degree_') or c.startswith('ratio_')]
    result.loc[sampled,[c for c in affected if c in result]]=np.nan
    result['clean_original_faces_sampled']=sampled.astype(float)
    return result
