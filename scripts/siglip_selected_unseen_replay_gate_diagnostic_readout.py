"""Read-only localization for an already-written known-3074 replay diagnostic."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def summary(delta: np.ndarray, ids: np.ndarray, start: int, stop: int) -> dict:
    local = delta[start:stop]
    flat = np.argsort(local.ravel())[-10:][::-1]
    rows = []
    for position in flat:
        row, label = np.unravel_index(position, local.shape)
        rows.append({'manifest_index': int(start + row), 'item_id': str(ids[start + row]),
                     'label_index': int(label), 'abs_delta': float(local[row, label])})
    return {'rows': int(stop - start), 'max_abs_delta': float(local.max()),
            'mean_abs_delta': float(local.mean()), 'top10': rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    expected_ids = sum((manifest['parts'][name]['ids'] for name in ('train', 'calibration', 'screen')), [])
    diagnostic = np.load(args.predictions, allow_pickle=False)
    ids = diagnostic['ids'].astype(str)
    probabilities = diagnostic['contiguous64'].astype(np.float32)
    reference = np.load(args.reference, allow_pickle=False)['probabilities'].astype(np.float32)
    if ids.tolist() != expected_ids or probabilities.shape != reference.shape != (3074, 11):
        raise ValueError('known3074 diagnostic alignment mismatch')
    delta = np.abs(probabilities - reference)
    output = {'scope': 'read-only existing 3074 predictions and selected reference; no labels or additional IDs read',
              'all': summary(delta, ids, 0, 3074),
              'parts': {'train': summary(delta, ids, 0, 1553),
                        'calibration': summary(delta, ids, 1553, 2053),
                        'screen': summary(delta, ids, 2053, 3074)}}
    args.output.write_text(json.dumps(output, indent=2) + '\n')
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
