import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
import json,hashlib
import numpy as np
import pandas as pd
from build import P,BASE,STAT,SOURCES
old=P.parent/'20260907_relative_geometry_features_r01'
a=np.load(P/'features.npz');b=np.load(old/'features.npz')
for k in ['ids','item_id','feature_names','source_feature_names','fold']:np.testing.assert_array_equal(a[k],b[k])
ref=np.isin(a['fold'],[0,2]);np.testing.assert_array_equal(a['reference_ids'],a['ids'][ref]);assert ref.sum()==5999 and (~ref).sum()==2965
raw=np.concatenate([pd.read_csv(f,usecols=['item_id']+cols).set_index('item_id').loc[a['ids'],cols].to_numpy(float) for f,cols in zip(SOURCES[:2],[BASE,STAT])],axis=1)
assert np.isfinite(raw).all();np.testing.assert_array_equal(a['fit_median'],np.median(raw[ref],axis=0));iqr=np.percentile(raw[ref],75,axis=0)-np.percentile(raw[ref],25,axis=0);np.testing.assert_array_equal(a['fit_raw_iqr'],iqr);np.testing.assert_array_equal(a['fit_iqr'],iqr)
old_expected=json.loads((old/'results.json').read_text())['features_sha256'];actual=hashlib.sha256((old/'features.npz').read_bytes()).hexdigest();assert actual==old_expected
out={'same_ids_columns_folds_as_fold0':True,'reference_ids_exact_original_fold0_and2':True,'independent_reference_median_iqr_exact':True,'original_fold0_cache_unchanged_sha256':actual,'fit_statistics_differ_from_fold0_columns':int((a['fit_median']!=b['fit_median']).sum()),'reference_ids_sha256':hashlib.sha256('\n'.join(a['reference_ids']).encode()).hexdigest(),'query_ids_sha256':hashlib.sha256('\n'.join(a['ids']).encode()).hexdigest(),'held_ids_sha256':hashlib.sha256('\n'.join(a['ids'][~ref]).encode()).hexdigest()}
(P/'replication_checks.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
