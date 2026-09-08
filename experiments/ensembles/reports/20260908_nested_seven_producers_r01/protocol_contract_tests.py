from copy import deepcopy
from protocol_validator import validate_job_matrix

def fixture():
    sources=[{'name':f's{i}','supervised_initialization':False,'warm_start_checkpoint':None,'input_kind':'raw_geometry' if i==6 else 'frozen_label_free_embedding','feature_selection_scope':'none','recipe_sha256':'a'*64} for i in range(7)]
    partitions={};jobs=[]
    for outer in range(3):
        dev=[f'o{outer}d{i}' for i in range(6)];cal=[f'o{outer}c{i}' for i in range(2)];held=[f'o{outer}h{i}' for i in range(3)]
        inner=[]
        for k in range(3):
            val=dev[2*k:2*k+2];fit=[x for x in dev if x not in val];inner.append({'fit':fit,'validation':val})
        partitions[str(outer)]={'development':dev,'calibration':cal,'held':held,'inner':inner}
        for s in sources:
            for k,q in enumerate(inner):jobs.append({'id':f"{s['name']}_o{outer}_i{k}",'source':s['name'],'outer':outer,'inner':k,'role':'inner','fit_ids':q['fit'],'predict_ids':q['validation'],'seed':42,'output_dir':'o','checkpoint_dir':'m'})
            jobs.append({'id':f"{s['name']}_o{outer}_dev",'source':s['name'],'outer':outer,'inner':None,'role':'dev','fit_ids':dev,'predict_ids':cal+held,'seed':42,'output_dir':'o','checkpoint_dir':'m'})
    return jobs,sources,partitions

def test_valid_84_job_matrix():
    assert validate_job_matrix(*fixture())['jobs']==84

def test_outer_held_or_cal_in_fit_rejected():
    jobs,sources,p=fixture();jobs[0]['fit_ids'].append(p['0']['held'][0])
    try:validate_job_matrix(jobs,sources,p)
    except ValueError:pass
    else:raise AssertionError('outer-held fit leak accepted')

def test_supervised_warm_start_rejected():
    jobs,sources,p=fixture();sources[0]['supervised_initialization']=True;sources[0]['warm_start_checkpoint']='old.pt'
    try:validate_job_matrix(jobs,sources,p)
    except ValueError:pass
    else:raise AssertionError('supervised warm start accepted')

def test_global_label_selected_features_rejected():
    jobs,sources,p=fixture();sources[2]['feature_selection_scope']='global_supervised'
    try:validate_job_matrix(jobs,sources,p)
    except ValueError:pass
    else:raise AssertionError('global label-selected feature list accepted')

def test_fit_only_selector_requires_internal_manifest():
    jobs,sources,p=fixture();sources[2]['feature_selection_scope']='fit_only_supervised'
    try:validate_job_matrix(jobs,sources,p)
    except ValueError:pass
    else:raise AssertionError('untracked fit-only selector accepted')
