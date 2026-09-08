from __future__ import annotations

import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from src.config import SUBMISSION_COLUMNS
from src.paths import resolve_data_root, resolve_split_dir
from src.paths_v2 import build_file_index_strict
from src.input_contracts import authoritative_test_ids, require_exact_id_coverage


def main():
    p = argparse.ArgumentParser(); p.add_argument("submission"); p.add_argument("--data", default="data"); p.add_argument("--test-ids", help="explicit authoritative test ID CSV"); args = p.parse_args()
    root = resolve_data_root(args.data); frame = pd.read_csv(args.submission, dtype={"item_id": str})
    expected_columns = ["item_id", *SUBMISSION_COLUMNS]
    if frame.columns.tolist() != expected_columns:
        raise ValueError(f'Submission columns must be exactly {expected_columns}')
    if frame.isna().any().any():
        raise ValueError('Submission contains missing values')
    if not frame.item_id.is_unique:
        raise ValueError('item_id must be unique')
    expected_ids = authoritative_test_ids(args.data, root, args.test_ids)
    png_ids = list(build_file_index_strict(resolve_split_dir(root, "test"), ".png"))
    require_exact_id_coverage(png_ids, expected_ids, name="test PNG")
    require_exact_id_coverage(frame.item_id, expected_ids, name="submission")
    if not frame[SUBMISSION_COLUMNS].isin([0, 1]).all().all():
        raise ValueError('Predictions must be binary')
    print(f"VALID: {len(frame)} rows; rates={frame[SUBMISSION_COLUMNS].mean().round(4).to_dict()}")


if __name__ == "__main__": main()
