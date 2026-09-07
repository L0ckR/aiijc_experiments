"""Build resumable extra features, preserving all existing feature caches."""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from tqdm import tqdm
from src.topology import welded_topology
from src.paths import build_file_index, resolve_data_root, resolve_split_dir


def one(record):
    item, filename, cache = record
    destination = Path(cache) / f"{item}.json"
    if destination.exists():
        return json.loads(destination.read_text())
    try:
        with np.load(filename) as mesh:
            row = {"item_id": item, **welded_topology(mesh['vertices'], mesh['faces'])}
    except Exception as exc:
        row = {"item_id": item, "weld_topology_available": 0.0, "topology_error": type(exc).__name__}
    temporary = destination.with_suffix('.tmp')
    temporary.write_text(json.dumps(row))
    temporary.replace(destination)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data/AIC_data')
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    root = resolve_data_root(args.data)
    for split in ['train', 'test']:
        cache = root / f'{split}_topology_cache'; cache.mkdir(exist_ok=True)
        index = build_file_index(resolve_split_dir(root, split), '.npz')
        records = [(item, str(path), str(cache)) for item,path in sorted(index.items())]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(tqdm(pool.map(one, records, chunksize=1), total=len(records), desc=split))
        frame = pd.DataFrame(rows)
        frame.to_csv(root / f'{split}_topology.csv', index=False)
        print(split, 'available', frame.weld_topology_available.sum(), '/', len(frame), flush=True)


if __name__ == '__main__':
    main()
