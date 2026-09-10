#!/usr/bin/env python3
from __future__ import annotations

import argparse, csv, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[5]

def sha(p: Path) -> str:
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--config',required=True); a=ap.parse_args()
    cp=ROOT/a.config; cfg=json.loads(cp.read_text())
    for p,h in cfg['input_sha256'].items(): assert sha(ROOT/p)==h,(p,sha(ROOT/p),h)
    out=ROOT/cfg['output']; assert out.is_dir()
    for name in cfg['outputs']: assert not (out/name).exists(),name
    labels=cfg['labels']; sources=cfg['source_order']
    mapping=json.loads((ROOT/cfg['hidden_mapping']).read_text())
    controls=mapping['rows']
    assert len(controls)==24 and len({x['item_id'] for x in controls})==24
    for c in controls: c['selection_reason']='good_control' if int(c['labels']['quality'])==1 else 'low_control_target_stratified'
    assert sum(int(x['labels']['quality'])==1 for x in controls)==12
    previous=json.loads((ROOT/cfg['previous_selection_mapping']).read_text())
    previous_ids={x['item_id'] for x in previous if x['split']=='train'}
    assert not ({x['item_id'] for x in controls} & previous_ids)
    annotation_rows=json.loads((ROOT/cfg['annotations_root']).read_text())
    ann={x['review_id']:('root',x) for x in annotation_rows}
    assert len(ann)==24 and set(ann)=={x['review_id'] for x in controls}
    n=np.load(ROOT/cfg['nested_predictions'],allow_pickle=False)
    e=np.load(ROOT/cfg['overlap_predictions'],allow_pickle=False)
    assert n['item_id'].astype(str).tolist()==e['item_id'].astype(str).tolist()
    ids=n['item_id'].astype(str).tolist(); loc={v:i for i,v in enumerate(ids)}
    assert len(loc)==8964 and np.array_equal(n['labels'],e['labels'])
    assert np.array_equal(n['outer_fold'],e['outer_fold'])
    assert np.array_equal(n['stack7_binary'],e['stack_binary'])
    assert e['source_raw'].shape==(8964,11,7) and e['block_v2_votes'].shape==(8964,11,7)
    frame=pd.read_csv(ROOT/cfg['train_labels'],dtype={'item_id':str}).set_index('item_id')
    assert set(frame.index)==set(ids)
    y=frame.loc[ids,labels].to_numpy(np.int8)
    assert np.array_equal(y,n['labels'])
    cases=[]; rows=[]
    cats={t:{k:0 for k in cfg['comparison_categories']} for t in labels}
    srcsum={s:{t:{'correct':0,'wrong':0} for t in labels} for s in sources}
    for c in controls:
        i=loc[c['item_id']]; reviewer,a0=ann[c['review_id']]
        orig={t:int(y[i,j]) for j,t in enumerate(labels)}
        assert orig=={t:int(c['labels'][t]) for t in labels}
        manual={**a0['labels'],'quality':a0['quality']}; assert set(manual)==set(labels)
        assert all(v in (0,1,None) for v in manual.values())
        sb={t:int(n['stack7_binary'][i,j]) for j,t in enumerate(labels)}
        sp={t:float(n['stack7_probability'][i,j]) for j,t in enumerate(labels)}
        sv={s:{t:int(e['block_v2_votes'][i,j,k]) for j,t in enumerate(labels)} for k,s in enumerate(sources)}
        sr={s:{t:float(e['source_raw'][i,j,k]) for j,t in enumerate(labels)} for k,s in enumerate(sources)}
        pt={}
        for j,t in enumerate(labels):
            m=manual[t]; truth=orig[t]; sc=sb[t]
            if m is None: cat='manualunknown'; mc=None
            else:
                mc=m==truth
                cat=('bothcorrect' if mc and sc==truth else 'manualcorrect_stackwrong' if mc else 'manualwrong_stackcorrect' if sc==truth else 'bothwrong')
            cats[t][cat]+=1
            se={s:int(sv[s][t]!=truth) for s in sources}
            for s in sources: srcsum[s][t]['wrong' if se[s] else 'correct']+=1
            pt[t]={'original':truth,'manual':m,'manual_correct':mc,'stack7_binary':sc,'stack7_probability':sp[t],
                   'stack7_correct':sc==truth,'source_votes':{s:sv[s][t] for s in sources},
                   'source_raw_probability':{s:sr[s][t] for s in sources},'source_errors':se,'category':cat}
            row={'review_id':c['review_id'],'item_id':c['item_id'],'reviewer':reviewer,'control_group':'good' if truth==1 and t=='quality' else ('low' if c['selection_reason'].startswith('low_') else 'good'),'outer_fold':int(n['outer_fold'][i]),'target':t,**pt[t]}
            row.pop('source_votes'); row.pop('source_raw_probability'); row.pop('source_errors')
            for s in sources: row[f'{s}_vote']=sv[s][t]; row[f'{s}_raw_probability']=sr[s][t]; row[f'{s}_error']=se[s]
            rows.append(row)
        group='good' if c['selection_reason']=='good_control' else 'low'
        cases.append({'review_id':c['review_id'],'item_id':c['item_id'],'reviewer':reviewer,'control_group':group,
          'selection_reason':c['selection_reason'],'image_path':f"data/root_blind_train_review_20260910_r01/full_images/{c['review_id']}.png",'outer_fold':int(n['outer_fold'][i]),
          'original_labels':orig,'manual_labels':manual,'manual_unknown_targets':[t for t in labels if manual[t] is None],
          'stack7_oof_binary':sb,'stack7_oof_probability':sp,'source_votes':sv,'source_raw_probability':sr,
          'expert_positive_votes':{t:sum(sv[s][t] for s in sources) for t in labels},'per_target':pt})
    cases_doc={'schema_version':1,'labels':labels,'source_order':sources,'cases':cases}
    (out/'cases.json').write_text(json.dumps(cases_doc,indent=2,ensure_ascii=False)+'\n')
    with (out/'cases.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    overall={k:sum(cats[t][k] for t in labels) for k in cfg['comparison_categories']}
    source_overall={s:{'correct':sum(srcsum[s][t]['correct'] for t in labels),'wrong':sum(srcsum[s][t]['wrong'] for t in labels)} for s in sources}
    summary={'status':'passed','scope':{'controls':24,'good':12,'low':12,'reviewers':{'root':24},'rows_case_target':264},
      'per_target_three_way':cats,'overall_three_way':overall,'per_source_per_target':srcsum,'per_source_overall':source_overall,
      'provenance':cfg['provenance'],'limitations':cfg['limitations']}
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    outputs={p:sha(out/p) for p in ('cases.json','cases.csv','summary.json')}
    result={'status':'passed','config_sha256':sha(cp),'diagnostic_sha256':sha(Path(__file__)),'input_sha256':cfg['input_sha256'],'output_sha256':outputs,'summary':summary['scope']}
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))

if __name__=='__main__': main()
