"""Explicit canonical bundle for historical reproduce_final.py FP32 ConvNeXt ensemble.
Raw organizer PNG/NPZ are excluded and must be supplied separately. Not beststat10.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import tarfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
MODEL_DIRS=('experiments/baseline_and_other/models/models',
            'experiments/baseline_and_other/models/models_runA',
            'experiments/ensembles/models/models_runB')
LABELS=('abstract','artifacts','intersection','lowpoly','noisy','open','partial','scale','set','simple','quality')
CACHES=('outputs/fp32_replay/models/test_image_probabilities.csv',
        'outputs/fp32_replay/models_runA/test_image_probabilities.csv',
        'outputs/fp32_replay/models/test_geometry_probabilities.csv',
        'outputs/fp32_replay/models_runB/test_image_probabilities.csv')


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def expected_folds(root):
    evidence=[]
    for name in ('training_config.json','catboost_training_config.json'):
        p=root/name
        if p.exists():
            n=json.loads(p.read_text())['folds']
            if type(n) is not int or n<1:raise ValueError('Invalid fold count: '+str(p))
            evidence.append(set(range(n)))
    p=root/'folds.csv'
    if p.exists():
        with p.open(newline='') as f:rows=list(csv.DictReader(f))
        if not rows or len({x['item_id'] for x in rows})!=len(rows) or any(not x['item_id'] for x in rows):
            raise ValueError('Invalid fold IDs: '+str(p))
        vals=[float(x['fold']) for x in rows]
        if any(not v.is_integer() or v<0 for v in vals):raise ValueError('Invalid fold assignment')
        evidence.append(set(map(int,vals)))
    if not evidence or any(x!=evidence[0] for x in evidence):raise ValueError('Missing/conflicting authoritative fold metadata: '+str(root))
    if evidence[0]!={0,1,2}:raise ValueError('This historical bundle requires exactly three proven folds')
    return sorted(evidence[0])


def read_csv_rows(path, columns):
    with Path(path).open(newline='') as f:
        reader=csv.DictReader(f)
        if reader.fieldnames!=list(columns):raise ValueError('CSV schema mismatch: '+str(path))
        rows=list(reader)
    if not rows or any(None in row or any(v is None for v in row.values()) for row in rows):
        raise ValueError('Empty or ragged CSV: '+str(path))
    ids=[row['item_id'] for row in rows]
    if any(not x or x.strip()!=x for x in ids) or len(set(ids))!=len(ids):
        raise ValueError('Empty/duplicate/whitespace IDs: '+str(path))
    return rows,ids


def unit_number(value):
    if isinstance(value,bool):raise ValueError('Boolean is not a numeric probability')
    x=float(value)
    if not math.isfinite(x) or not 0<=x<=1:raise ValueError('Expected finite number in [0,1]')
    return x


def validate_probability_csv(path,expected_ids,binary=False):
    columns=['item_id',*[label if binary else 'p_OUTPUT:'+label for label in LABELS]]
    rows,ids=read_csv_rows(path,columns)
    if set(ids)!=set(expected_ids):raise ValueError('CSV test-ID coverage mismatch: '+str(path))
    for row in rows:
        for name in columns[1:]:
            x=unit_number(row[name])
            if binary and row[name] not in ('0','1'):raise ValueError('Submission must contain binary integer tokens')
    return len(rows)


def validate_calibration(config):
    targets={'OUTPUT:'+label for label in LABELS}
    if not isinstance(config.get('thresholds'),dict) or set(config['thresholds'])!=targets:
        raise ValueError('Calibration must provide exactly eleven canonical thresholds')
    for value in config['thresholds'].values():unit_number(value)
    unit_number(config['quality_alpha'])
    if config['quality_rule'] not in ('max','product'):raise ValueError('Unsupported quality rule')


def validate_cached_contract(root):
    _,ids=read_csv_rows(root/'data/test.csv',['item_id'])
    for relative in CACHES:validate_probability_csv(root/relative,ids)
    validate_probability_csv(root/'outputs/fp32_replay/submission.csv',ids,binary=True)
    config=json.loads((root/'outputs/fp32_replay/ensemble.json').read_text())
    validate_calibration(config)
    weights=config.get('weights')
    if not isinstance(weights,list) or len(weights)!=11:raise ValueError('Expected11x4 blend weights')
    for row in weights:
        if not isinstance(row,list) or len(row)!=4:raise ValueError('Expected11x4 blend weights')
        values=[unit_number(v) for v in row]
        if abs(sum(values)-1)>1e-6:raise ValueError('Blend weights must sum to1 within1e-6')
    for directory in MODEL_DIRS:validate_calibration(json.loads((root/directory/'calibration.json').read_text()))
    base=json.loads((root/MODEL_DIRS[0]/'ensemble.json').read_text());validate_calibration(base)
    if set(base.get('image_weights',{}))!={'OUTPUT:'+label for label in LABELS}:raise ValueError('Expected eleven base image weights')
    for v in base['image_weights'].values():unit_number(v)
    return {'test_rows':len(ids),'probability_files':4,'id_order_policy':'unique equal coverage; arbitrary row order accepted','probability_range':[0,1],'weight_sum_atol':1e-6,'submission_binary':True}


def inventory(root=ROOT):
    root=Path(root);mapping={};fold_metadata={}
    def add(relative,source=None):
        p=root/(source or relative)
        if not p.is_file():raise FileNotFoundError('Required bundle file: '+str(p))
        if Path(relative).is_absolute() or '..' in Path(relative).parts:raise ValueError('Unsafe archive name')
        if relative in mapping and mapping[relative]!=p:raise ValueError('Duplicate archive destination')
        mapping[relative]=p
    for directory in MODEL_DIRS:
        d=root/directory;folds=expected_folds(d);fold_metadata[directory]=folds
        expected={d/f'fold_{i}.pt' for i in folds}
        if set(d.glob('fold_*.pt'))!=expected:raise ValueError('Missing/unexpected image fold weights: '+directory)
        for p in sorted(expected):add(p.relative_to(root).as_posix())
        add(directory+'/calibration.json')
        # Metadata are required when present, but absent historical config is not invented.
        for name in ('folds.csv','training_config.json','catboost_training_config.json'):
            if (d/name).exists():add(directory+'/'+name)
    base=MODEL_DIRS[0]
    for name in ('ensemble.json','catboost.json'):add(base+'/'+name)
    cat=root/base/'catboost';expected_dirs={cat/f'fold_{i}' for i in fold_metadata[base]}
    if set(cat.glob('fold_*'))!=expected_dirs:raise ValueError('Missing/unexpected CatBoost fold directory')
    for d in sorted(expected_dirs):
        expected={d/(label+'.cbm') for label in LABELS}
        if set(d.glob('*.cbm'))!=expected:raise ValueError('Missing/unexpected CatBoost label models: '+str(d))
        for p in sorted(expected):add(p.relative_to(root).as_posix())
    for p in (*CACHES,'outputs/fp32_replay/ensemble.json','outputs/fp32_replay/submission.csv',
              'data/AIC_data/train.csv','data/AIC_data/train_features.csv','data/AIC_data/test_features.csv','README.md'):
        add(p)
    config=json.loads((root/'outputs/fp32_replay/ensemble.json').read_text())
    if config.get('test_sources')!=list(CACHES):raise ValueError('Cached recipe differs from the explicit historical four-source inventory')
    # Test IDs really live in data/test.csv; also materialize the organizer-relative name.
    add('data/test.csv');add('data/AIC_data/test.csv','data/test.csv')
    if (root/'data/AIC_data/test.csv').exists() and sha(root/'data/AIC_data/test.csv')!=sha(root/'data/test.csv'):
        raise ValueError('Conflicting test ID files')
    for directory,pattern in [('src','*.py'),('scripts','*.py'),('','requirements*.txt')]:
        paths=sorted((root/directory).glob(pattern))
        if not paths:raise FileNotFoundError('Required source family is empty: '+directory+'/'+pattern)
        for p in paths:
            if p.is_file():add(p.relative_to(root).as_posix())
    for p in ('scripts/reproduce_final.py','scripts/predict.py','scripts/predict_runB_blend.py',
              'scripts/experiment_paths.py','scripts/validate_submission.py'):
        add(p)
    csv_validation=validate_cached_contract(root)
    rows=[dict(path=name,source=str(path.relative_to(root)),bytes=path.stat().st_size,sha256=sha(path),
               materialized_regular_file=True,source_is_symlink=path.is_symlink()) for name,path in sorted(mapping.items())]
    manifest=dict(schema='historical_convnext_fp32_bundle_v2',entrypoint='scripts/reproduce_final.py',
                  not_beststat10=True,raw_png_npz_included=False,model_folds=fold_metadata,
                  image_checkpoints=sum(x['path'].endswith('.pt') for x in rows),
                  catboost_checkpoints=sum(x['path'].endswith('.cbm') for x in rows),
                  csv_validation=csv_validation,files=rows,total_payload_bytes=sum(x['bytes'] for x in rows))
    assert manifest['image_checkpoints']==9 and manifest['catboost_checkpoints']==33
    return mapping,manifest


def write_archive(output,mapping,manifest):
    output=Path(output)
    if output.exists():raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    with tarfile.open(output,'w') as archive:
        for row in manifest['files']:
            path=mapping[row['path']]
            if sha(path)!=row['sha256'] or path.stat().st_size!=row['bytes']:raise ValueError('Source changed after inventory: '+str(path))
            # Always regular bytes, even when source is a symlink to external storage.
            info=tarfile.TarInfo('ai_challenge_solution/'+row['path']);info.size=row['bytes'];info.mode=0o644
            with path.open('rb') as stream:archive.addfile(info,stream)
        raw=(json.dumps(manifest,indent=2)+'\n').encode();info=tarfile.TarInfo('ai_challenge_solution/bundle_manifest.json');info.size=len(raw);info.mode=0o644
        archive.addfile(info,io.BytesIO(raw))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--dry-run',action='store_true');ap.add_argument('--manifest-out',type=Path)
    ap.add_argument('--out',type=Path,default=ROOT/'dist/ai_challenge_solution.tar');args=ap.parse_args()
    mapping,manifest=inventory()
    if args.manifest_out:
        args.manifest_out.parent.mkdir(parents=True,exist_ok=True);args.manifest_out.write_text(json.dumps(manifest,indent=2)+'\n')
    if not args.dry_run:write_archive(args.out,mapping,manifest)
    print(json.dumps({'dry_run':args.dry_run,'files':len(mapping),'image_checkpoints':9,'catboost_checkpoints':33,
                      'payload_bytes':manifest['total_payload_bytes'],'archive':None if args.dry_run else str(args.out)},indent=2))

if __name__=='__main__':main()
