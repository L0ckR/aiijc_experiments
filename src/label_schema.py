"""Strict CSV adapter for official and public label/probability column names."""
import csv
import numpy as np
import pandas as pd
from .config import TARGET_COLUMNS


def read_target_csv(path, *, probabilities=False):
    with open(path, newline='', encoding='utf-8-sig') as stream:
        try:
            header = next(csv.reader(stream))
        except StopIteration as error:
            raise ValueError('Empty CSV') from error
    if len(header) != len(set(header)):
        raise ValueError('Duplicate CSV column names')
    frame = pd.read_csv(path, dtype={'item_id': str})
    if 'item_id' not in frame or frame.item_id.isna().any() or not frame.item_id.is_unique:
        raise ValueError('Missing or duplicate item_id')
    prefix = 'p_' if probabilities else ''
    rename = {}
    for target in TARGET_COLUMNS:
        canonical = prefix + target
        alias = prefix + target.removeprefix('OUTPUT:')
        present = [name for name in (canonical, alias) if name in frame]
        if len(present) != 1:
            raise ValueError(f'Expected exactly one column for {canonical}; missing, partial or duplicate schema')
        rename[present[0]] = canonical
    frame = frame.rename(columns=rename)
    columns = [prefix + target for target in TARGET_COLUMNS]
    values = frame[columns].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1):
        raise ValueError('Targets/probabilities must be finite in [0,1]')
    if not probabilities and not np.isin(values, [0, 1]).all():
        raise ValueError('Labels must be binary')
    return frame
