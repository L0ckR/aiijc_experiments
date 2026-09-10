"""Read-only outer-safe Stack7-teacher versus frozen KD-student gap analysis."""
from __future__ import annotations
import argparse, hashlib, json, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score
from src.config import TARGET_COLUMNS
from src.nested_seven_contract import ids_sha256, validate_plan

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def validate_binary_labels_before_cast(value: np.ndarray) -> np.ndarray:
    raw=np.asarray(value)
    if raw.ndim != 2 or raw.shape[1] != 11 or not np.isin(raw,[0,1]).all():
        raise ValueError('labels must be binary before cast')
    return raw.astype(np.int8)

def confusion(y,b):
    return {'tp':int(((y==1)&(b==1)).sum()),'fp':int(((y==0)&(b==1)).sum()),'fn':int(((y==1)&(b==0)).sum()),'f1':float(f1_score(y,b,zero_division=0))}

def complementarity(y,teacher,student):
    if y.shape!=teacher.shape or y.shape!=student.shape or not np.isin(y,[0,1]).all() or not np.isin(teacher,[0,1]).all() or not np.isin(student,[0,1]).all():raise ValueError('binary matrix')
    out=[]
    for j,name in enumerate(TARGET_COLUMNS):
        t,s=teacher[:,j],student[:,j]; truth=y[:,j]
        out.append({'target':name,'support':int(truth.sum()),'teacher':confusion(truth,t),'student':confusion(truth,s),'teacher_correct_student_wrong':int(((t==truth)&(s!=truth)).sum()),'student_correct_teacher_wrong':int(((s==truth)&(t!=truth)).sum()),'both_wrong':int(((s!=truth)&(t!=truth)).sum()),'binary_disagreement':int((t!=s).sum())})
    return out

def quality_cohorts(y,teacher,student):
    good=y.astype(bool);t=teacher.astype(bool);s=student.astype(bool)
    names={'good_both_tp':good&t&s,'good_teacher_only_tp':good&t&~s,'good_student_only_tp':good&~t&s,'good_both_fn':good&~t&~s,'bad_both_tn':~good&~t&~s,'bad_teacher_only_fp':~good&t&~s,'bad_student_only_fp':~good&~t&s,'bad_both_fp':~good&t&s}
    if not np.array_equal(sum(x.astype(int) for x in names.values()),np.ones(len(y),int)):raise AssertionError('quality partition')
    return {k:int(v.sum()) for k,v in names.items()}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);args=ap.parse_args();cfg=json.loads(args.config.read_text());out=Path(cfg['output'])
    if out.exists():raise FileExistsError('fresh output')
    required={'scripts/analyze_kd_teacher_student_gap_r01.py',cfg['labels'],cfg['splits'],cfg['teacher_predictions'],cfg['teacher_results'],cfg['teacher_completion_audit'],cfg['student_predictions'],cfg['student_results'],cfg['student_config'],'src/config.py','src/nested_seven_contract.py'}
    if set(cfg['input_sha256'])!=required:raise ValueError('exact static pin set')
    for p,h in cfg['input_sha256'].items():
        if sha(p)!=h:raise ValueError('changed input '+p)
    plan=json.loads(Path(cfg['splits']).read_text());validate_plan(plan);splits=plan['outer_splits']
    teacher_result=json.loads(Path(cfg['teacher_results']).read_text());audit=json.loads(Path(cfg['teacher_completion_audit']).read_text())
    if teacher_result.get('status')!='completed' or audit.get('status')!='pass' or audit.get('held_recipe_binary_replay_exact',{}).get('stack7') is not True or audit.get('results_sha256')!=sha(cfg['teacher_results']) or audit.get('predictions_sha256')!=sha(cfg['teacher_predictions']):raise ValueError('teacher completion provenance')
    student_result=json.loads(Path(cfg['student_results']).read_text());student_cfg=json.loads(Path(cfg['student_config']).read_text())
    if student_result.get('status')!='completed' or student_result.get('config_sha256')!=sha(cfg['student_config']) or student_cfg.get('nested_results')!=cfg['teacher_results']:raise ValueError('student provenance')
    with np.load(cfg['teacher_predictions'],allow_pickle=False) as z:
        tid=z['item_id'].astype(str);labels=z['labels'].copy();fold=z['outer_fold'].copy();teacher_raw=z['stack7_probability'].copy();teacher_binary=z['stack7_binary'].copy();per_outer={o:{'cal':z[f'o{o}_stack7_cal_q'].copy(),'held':z[f'o{o}_stack7_held_q'].copy()} for o in range(3)}
    with np.load(cfg['student_predictions'],allow_pickle=False) as z:
        sid=z['pooled_item_id'].astype(str);sfold=z['pooled_outer_fold'].copy();student={seed:{'raw':z[f'pooled_oof_stack7_kd_seed{seed}_raw'].copy(),'binary':z[f'pooled_oof_stack7_kd_seed{seed}_binary'].copy()} for seed in (42,43)};student_outer={o:{seed:{'ids':z[f'o{o}_item_id'].astype(str),'raw':z[f'o{o}_stack7_kd_seed{seed}_raw'].copy(),'binary':z[f'o{o}_stack7_kd_seed{seed}_binary'].copy()} for seed in (42,43)} for o in range(3)}
    canonical=pd.read_csv(cfg['labels'],dtype={'item_id':str}).set_index('item_id')
    canonical_raw=canonical.loc[tid,TARGET_COLUMNS].to_numpy()
    canonical_labels=validate_binary_labels_before_cast(canonical_raw)
    if len(tid)!=8964 or len(set(tid))!=8964 or tid.tolist()!=plan['item_ids'] or tid.tolist()!=sid.tolist() or not np.array_equal(fold,sfold) or not np.array_equal(labels,canonical_labels):raise ValueError('canonical ID/label alignment')
    if teacher_raw.shape!=(8964,11) or teacher_binary.shape!=(8964,11) or not np.isfinite(teacher_raw).all() or np.any((teacher_raw<0)|(teacher_raw>1)) or not np.isin(teacher_binary,[0,1]).all():raise ValueError('teacher schema')
    for seed,record in student.items():
        if record['raw'].shape!=(8964,11) or not np.isfinite(record['raw']).all() or np.any((record['raw']<0)|(record['raw']>1)) or record['binary'].shape!=(8964,11) or not np.isin(record['binary'],[0,1]).all():raise ValueError('student schema')
    start=time.monotonic();loc={x:i for i,x in enumerate(tid)};out.mkdir(parents=True);outer_records=[];pooled={}
    for o,outer in enumerate(splits):
        cal=[str(x) for x in outer['cal_ids']];held=[str(x) for x in outer['held_ids']];hi=np.asarray([loc[x] for x in held]);ci=np.asarray([loc[x] for x in cal])
        if hi.shape!=(len(held),) or not np.all(fold[hi]==o) or set(cal)&set(held):raise ValueError('outer plan alignment')
        if per_outer[o]['cal'].shape!=(len(cal),11) or per_outer[o]['held'].shape!=(len(held),11) or not np.array_equal(per_outer[o]['held'],teacher_raw[hi]):raise ValueError('teacher held raw alignment')
        for seed in (42,43):
            rec=student_outer[o][seed];ncal=len(cal)
            if rec['ids'].tolist()!=cal+held or rec['raw'].shape!=(ncal+len(held),11) or not np.array_equal(rec['raw'][ncal:],student[seed]['raw'][hi]) or not np.array_equal(rec['binary'][ncal:],student[seed]['binary'][hi]):raise ValueError('student outer raw/binary alignment')
            y=labels[hi];t=teacher_binary[hi];s=student[seed]['binary'][hi];outer_records.append({'outer':o,'seed':seed,'held_ids_sha256':ids_sha256(held),'teacher_vs_student':complementarity(y,t,s),'quality_cohorts':quality_cohorts(y[:,-1],t[:,-1],s[:,-1]),'raw_ap_teacher':average_precision_score(y,teacher_raw[hi],average=None).tolist(),'raw_ap_student':average_precision_score(y,student[seed]['raw'][hi],average=None).tolist()})
    for seed in (42,43):
        pooled[str(seed)]={'teacher_vs_student':complementarity(labels,teacher_binary,student[seed]['binary']),'quality_cohorts':quality_cohorts(labels[:,-1],teacher_binary[:,-1],student[seed]['binary'][:,-1]),'raw_ap_teacher':average_precision_score(labels,teacher_raw,average=None).tolist(),'raw_ap_student':average_precision_score(labels,student[seed]['raw'],average=None).tolist()}
    result={'status':'completed','rows':8964,'seeds':[42,43],'teacher':'outer-safe Stack7 held predictions with its own outer calibration recipes','student':'frozen original KD outputs with separate student outer calibration recipes','comparability':'Both are calibrated/binarized per matching outer cal rows, but teacher is a seven-source meta ensemble while student is a SigLIP+geometry distillation student; deltas are descriptive capacity/modality gap evidence, not an oracle or achievable splice gain.','outer_records':outer_records,'pooled':pooled,'config_sha256':sha(args.config),'runner_sha256':sha(__file__),'input_sha256':cfg['input_sha256'],'seconds':time.monotonic()-start,'limitations':['No output replacement, blend, threshold refit, or training.','Teacher versus student differences conflate teacher capacity, seven source modalities, meta architecture, and distillation limits.']}
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'status':'completed','outer_records':len(outer_records),'seconds':result['seconds']}))
if __name__=='__main__':main()
