"""Quantify, but never silently accept, cross-environment prediction differences."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from src.config import SUBMISSION_COLUMNS, TARGET_COLUMNS


def align(reference, actual, columns):
    for frame in [reference,actual]:
        if frame.columns.tolist()!=['item_id',*columns]: raise ValueError('Column schema mismatch')
        if frame.isna().any().any() or not frame.item_id.is_unique: raise ValueError('Missing values or duplicate IDs')
    if set(reference.item_id)!=set(actual.item_id): raise ValueError('Object ID mismatch')
    ids=reference.item_id.tolist()
    return reference.set_index('item_id').loc[ids],actual.set_index('item_id').loc[ids]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--reference',required=True)
    parser.add_argument('--actual',required=True)
    parser.add_argument('--reference-probabilities')
    parser.add_argument('--actual-probabilities')
    parser.add_argument('--config')
    parser.add_argument('--out',default='reports/reproduction_comparison.json')
    args=parser.parse_args()
    def read(path): return pd.read_csv(path,dtype={'item_id':str})
    reference,actual=align(read(args.reference),read(args.actual),SUBMISSION_COLUMNS)
    if not reference.isin([0,1]).all().all() or not actual.isin([0,1]).all().all():
        raise ValueError('Non-binary predictions')
    changed=reference.to_numpy()!=actual.to_numpy()
    result={'rows':len(reference),'changed_labels':int(changed.sum()),
            'changed_objects':int(changed.any(axis=1).sum()),
            'per_class_changed':dict(zip(SUBMISSION_COLUMNS,changed.sum(axis=0).tolist())),
            'byte_identical':Path(args.reference).read_bytes()==Path(args.actual).read_bytes(),
            'reference_sha256':hashlib.sha256(Path(args.reference).read_bytes()).hexdigest(),
            'actual_sha256':hashlib.sha256(Path(args.actual).read_bytes()).hexdigest()}
    if bool(args.reference_probabilities)!=bool(args.actual_probabilities):
        raise ValueError('Supply both probability tables')
    differences=[{'item_id':reference.index[i],'label':SUBMISSION_COLUMNS[j],
                  'reference':int(reference.iloc[i,j]),'actual':int(actual.iloc[i,j])}
                 for i,j in zip(*np.where(changed))]
    if args.reference_probabilities:
        columns=[f'p_{c}' for c in TARGET_COLUMNS]
        rp,ap=align(read(args.reference_probabilities),read(args.actual_probabilities),columns)
        if set(rp.index)!=set(reference.index): raise ValueError('Probability/submission ID mismatch')
        rp,ap=rp.loc[reference.index],ap.loc[reference.index]
        delta=np.abs(rp.to_numpy()-ap.to_numpy())
        if not np.isfinite(delta).all(): raise ValueError('Non-finite probabilities')
        if not rp.ge(0).all().all() or not rp.le(1).all().all() or not ap.ge(0).all().all() or not ap.le(1).all().all():
            raise ValueError('Probabilities outside [0,1]')
        result['probabilities']={'max_absolute_difference':float(delta.max()),'mean_absolute_difference':float(delta.mean())}
        config=json.loads(Path(args.config).read_text()) if args.config else None
        if config:
            thresholds=np.asarray([config['thresholds'][c] for c in TARGET_COLUMNS])
            if not np.array_equal(rp.to_numpy()>=thresholds,reference.to_numpy()):
                raise ValueError('Reference labels do not match probabilities and thresholds')
            if not np.array_equal(ap.to_numpy()>=thresholds,actual.to_numpy()):
                raise ValueError('Actual labels do not match probabilities and thresholds')
        for row in differences:
            column=f"p_OUTPUT:{row['label']}"
            row['reference_probability']=float(rp.loc[row['item_id'],column])
            row['actual_probability']=float(ap.loc[row['item_id'],column])
            if config: row['threshold']=config['thresholds'][f"OUTPUT:{row['label']}"]
    result['differences']=differences
    output=Path(args.out);output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='differences'},indent=2))
    if result['changed_labels']: raise SystemExit(1)


if __name__=='__main__':main()
