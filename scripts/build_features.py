from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from tqdm.auto import tqdm

from src.features import extract_mesh_features
from src.paths import build_file_index, resolve_data_root, resolve_split_dir


from src.features import extract_render_features


def one(record: tuple[str, str, str]) -> dict:
    item_id, mesh_path, image_path = record
    try: return {"item_id": item_id, **extract_mesh_features(mesh_path), **extract_render_features(image_path)}
    except Exception as exc: return {"item_id": item_id, "feature_error": type(exc).__name__}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data"); parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(); root = resolve_data_root(args.data)
    for split in ("train", "test"):
        split_dir = resolve_split_dir(root, split)
        mesh_index, image_index = build_file_index(split_dir, ".npz"), build_file_index(split_dir, ".png")
        if set(mesh_index) != set(image_index): raise RuntimeError(f"PNG/NPZ item mismatch in {split}")
        records = sorted((item_id, str(path), str(image_index[item_id])) for item_id, path in mesh_index.items())
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(tqdm(pool.map(one, records, chunksize=4), total=len(records), desc=f"features/{split}"))
        frame = pd.DataFrame(rows).replace([float("inf"), float("-inf")], 0).fillna(0)
        output = root / f"{split}_features.csv"; frame.to_csv(output, index=False)
        print(f"Wrote {output}: {frame.shape}")


if __name__ == "__main__": main()
