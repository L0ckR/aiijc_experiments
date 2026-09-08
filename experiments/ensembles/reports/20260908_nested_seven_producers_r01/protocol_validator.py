"""Pure pre-run validator for the strict nested seven-producer job manifest."""
from collections import Counter

REQUIRED_JOB_KEYS={'id','source','outer','inner','role','fit_ids','predict_ids','seed','output_dir','checkpoint_dir'}

def validate_job_matrix(jobs,sources,partitions):
    names=[s['name'] for s in sources]
    if len(names)!=7 or len(set(names))!=7:raise ValueError('exactly seven unique sources required')
    for s in sources:
        if s.get('supervised_initialization') is not False or s.get('warm_start_checkpoint') is not None:
            raise ValueError('supervised checkpoint reuse forbidden')
        if s.get('input_kind') not in {'external_pretrained','frozen_label_free_embedding','raw_geometry'}:
            raise ValueError('source input is not label-free/raw')
        if s.get('feature_selection_scope') not in {'none','data_independent','fit_only_supervised'}:
            raise ValueError('feature selection scope must be explicit')
        if s.get('feature_selection_scope')=='fit_only_supervised' and not s.get('internal_fit_manifest'):
            raise ValueError('supervised selector requires fit-only internal-fit manifest')
        if not s.get('recipe_sha256') or len(s['recipe_sha256'])!=64:raise ValueError('fixed producer recipe hash required')
    if len(jobs)!=84 or len({j.get('id') for j in jobs})!=84:raise ValueError('expected 84 unique jobs')
    counts=Counter()
    for j in jobs:
        if set(j)!=REQUIRED_JOB_KEYS:raise ValueError('job schema mismatch')
        if j['source'] not in names or j['outer'] not in (0,1,2) or j['role'] not in ('inner','dev'):raise ValueError('job identity')
        fit=list(map(str,j['fit_ids']));pred=list(map(str,j['predict_ids']))
        if not fit or not pred or len(fit)!=len(set(fit)) or len(pred)!=len(set(pred)) or set(fit)&set(pred):raise ValueError('job ID overlap/duplicates')
        if type(j['seed']) is not int or not j['output_dir'] or not j['checkpoint_dir']:raise ValueError('job runtime fields')
        p=partitions[str(j['outer'])];dev=set(map(str,p['development']));cal=set(map(str,p['calibration']));held=set(map(str,p['held']))
        if (dev&cal) or (dev&held) or (cal&held):raise ValueError('outer partition overlap')
        if j['role']=='inner':
            if j['inner'] not in (0,1,2):raise ValueError('inner index')
            q=p['inner'][j['inner']];expected_fit=set(map(str,q['fit']));expected_pred=set(map(str,q['validation']))
            if set(fit)!=expected_fit or set(pred)!=expected_pred or not expected_fit|expected_pred==dev:raise ValueError('inner partition mismatch')
        else:
            if j['inner'] is not None or set(fit)!=dev or set(pred)!=(cal|held):raise ValueError('dev job partition mismatch')
        counts[(j['source'],j['outer'],j['role'])]+=1
    for source in names:
        for outer in (0,1,2):
            if counts[(source,outer,'inner')]!=3 or counts[(source,outer,'dev')]!=1:raise ValueError('incomplete source/outer jobs')
    return {'sources':7,'jobs':84,'outer_folds':3,'inner_jobs':63,'dev_jobs':21}
