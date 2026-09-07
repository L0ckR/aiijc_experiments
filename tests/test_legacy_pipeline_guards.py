import hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
import unittest,tempfile
import torch
from src.config import TARGET_COLUMNS
from src.label_schema import read_target_csv
from src.inference_preflight import preflight_components


def labels(path, prefix=True):
    pd.DataFrame({'item_id':['a'],**{(x if prefix else x.removeprefix('OUTPUT:')):[0] for x in TARGET_COLUMNS}}).to_csv(path,index=False)


def test_both_label_schemas(tmp_path):
    a,b=tmp_path/'a.csv',tmp_path/'b.csv';labels(a);labels(b,False)
    pd.testing.assert_frame_equal(read_target_csv(a),read_target_csv(b))


def test_schema_rejects_ambiguity(tmp_path,kind):
    p=tmp_path/'x.csv';labels(p);d=pd.read_csv(p)
    if kind=='duplicate_header':p.write_text(p.read_text().replace('item_id,','item_id,item_id,',1))
    else:
        if kind in ['duplicate_alias','conflicting_alias']:d['quality']=int(kind=='conflicting_alias')
        if kind=='partial':d=d.drop(columns=[TARGET_COLUMNS[0]])
        if kind=='nonbinary':d[TARGET_COLUMNS[0]]=.4
        if kind=='duplicate_id':d=pd.concat([d,d])
        d.to_csv(p,index=False)
    with unittest.TestCase().assertRaises(ValueError):read_target_csv(p)


def setup(root):
    (root/'training_config.json').write_text(json.dumps({'folds':2}))
    for i in range(2):torch.save({'fold':i,'columns':TARGET_COLUMNS},root/f'fold_{i}.pt')
    (root/'calibration.json').write_text('{}')


def test_missing_and_unknown_image_folds(tmp_path):
    setup(tmp_path);preflight_components(tmp_path)
    (tmp_path/'fold_1.pt').unlink()
    with unittest.TestCase().assertRaises(ValueError):preflight_components(tmp_path)
    (tmp_path/'training_config.json').unlink()
    with unittest.TestCase().assertRaises(ValueError):preflight_components(tmp_path)


def test_missing_catboost_never_falls_back(tmp_path):
    setup(tmp_path);(tmp_path/'ensemble.json').write_text('{}')
    with unittest.TestCase().assertRaises(ValueError):preflight_components(tmp_path)
    checkpoints,dirs,cal=preflight_components(tmp_path,image_only=True)
    assert not dirs and cal.name=='calibration.json'


def test_orphan_catboost_requires_explicit_image_only(tmp_path):
    setup(tmp_path);(tmp_path/'catboost_training_config.json').write_text('{"folds":2}')
    with unittest.TestCase().assertRaises(ValueError):preflight_components(tmp_path)
    checkpoints,dirs,cal=preflight_components(tmp_path,image_only=True)
    assert len(checkpoints)==2 and not dirs and cal.name=='calibration.json'


def test_checkpoint_metadata_optional_return_is_backward_compatible(tmp_path):
    setup(tmp_path)
    old=preflight_components(tmp_path);new=preflight_components(tmp_path,include_checkpoint_metadata=True)
    assert len(old)==3 and new[:3]==old and new[3]==[{},{}]


def test_required_catboost_labels_and_manifest(tmp_path):
    setup(tmp_path);(tmp_path/'ensemble.json').write_text('{}');(tmp_path/'catboost.json').write_text('{}')
    (tmp_path/'catboost_training_config.json').write_text('{"folds":2}')
    for i in range(2):
        d=tmp_path/'catboost'/f'fold_{i}';d.mkdir(parents=True)
        for label in TARGET_COLUMNS:(d/(label.removeprefix('OUTPUT:')+'.cbm')).write_bytes(b'cat')
    preflight_components(tmp_path)
    files=[p for p in tmp_path.rglob('*') if p.is_file()];h={p.relative_to(tmp_path).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (tmp_path/'inference_manifest.json').write_text(json.dumps({'sha256':h}));preflight_components(tmp_path)
    missing=dict(h);missing.pop('catboost_training_config.json')
    (tmp_path/'inference_manifest.json').write_text(json.dumps({'sha256':missing}))
    with unittest.TestCase().assertRaises(ValueError):preflight_components(tmp_path)
    (tmp_path/'inference_manifest.json').write_text(json.dumps({'sha256':h}))
    (tmp_path/'catboost/fold_1/quality.cbm').write_bytes(b'changed')
    with unittest.TestCase().assertRaises(ValueError):preflight_components(tmp_path)
    (tmp_path/'catboost/fold_1/quality.cbm').unlink()
    with unittest.TestCase().assertRaises(FileNotFoundError):preflight_components(tmp_path)


def test_conflicting_fold_metadata(tmp_path):
    setup(tmp_path);pd.DataFrame({'fold':[0,1,2]}).to_csv(tmp_path/'folds.csv',index=False)
    with unittest.TestCase().assertRaises(ValueError):preflight_components(tmp_path)


def test_checkpoint_metadata_and_manifest_extra_are_checked(tmp_path):
    setup(tmp_path)
    torch.save({'fold':1,'columns':TARGET_COLUMNS},tmp_path/'fold_0.pt')
    with unittest.TestCase().assertRaises(ValueError):preflight_components(tmp_path)
    setup(tmp_path);extra=tmp_path/'documented.bin';extra.write_bytes(b'ok')
    files=[p for p in tmp_path.rglob('*') if p.is_file()]
    hashes={p.relative_to(tmp_path).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (tmp_path/'inference_manifest.json').write_text(json.dumps({'sha256':hashes}))
    preflight_components(tmp_path);extra.write_bytes(b'changed')
    with unittest.TestCase().assertRaises(ValueError):preflight_components(tmp_path)
    extra.write_bytes(b'ok');hashes.pop('training_config.json')
    (tmp_path/'inference_manifest.json').write_text(json.dumps({'sha256':hashes}))
    with unittest.TestCase().assertRaises(ValueError):preflight_components(tmp_path)


def test_fold_item_coverage_and_empty_schema_are_rejected(tmp_path):
    setup(tmp_path)
    pd.DataFrame({'item_id':['same','same'],'fold':[0,1]}).to_csv(tmp_path/'folds.csv',index=False)
    with unittest.TestCase().assertRaises(ValueError):preflight_components(tmp_path)
    empty=tmp_path/'empty.csv';empty.write_text('')
    with unittest.TestCase().assertRaises(ValueError):read_target_csv(empty)


def test_probabilities_aliases_and_order(tmp_path):
    p=tmp_path/'p.csv';pd.DataFrame({'item_id':['a'],**{'p_'+x.removeprefix('OUTPUT:'):[i/11] for i,x in enumerate(reversed(TARGET_COLUMNS))}}).to_csv(p,index=False)
    d=read_target_csv(p,probabilities=True);assert all('p_'+x in d for x in TARGET_COLUMNS)


class LegacyPipelineGuardTests(unittest.TestCase):
    pass


def _wrap(function, kind=None):
    def run(self):
        with tempfile.TemporaryDirectory() as directory:
            if kind is None:function(Path(directory))
            else:function(Path(directory),kind)
    return run

for _name,_function in list(globals().items()):
    if _name.startswith('test_') and _name!='test_schema_rejects_ambiguity':
        setattr(LegacyPipelineGuardTests,_name,_wrap(_function))
for _kind in ['duplicate_header','duplicate_alias','conflicting_alias','partial','nonbinary','duplicate_id']:
    setattr(LegacyPipelineGuardTests,'test_schema_'+_kind,_wrap(test_schema_rejects_ambiguity,_kind))
