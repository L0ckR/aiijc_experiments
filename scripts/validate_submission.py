from __future__ import annotations

import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from src.config import SUBMISSION_COLUMNS
from src.paths import build_file_index, resolve_data_root, resolve_split_dir


def main():
    p = argparse.ArgumentParser(); p.add_argument("submission"); p.add_argument("--data", default="data"); args = p.parse_args()
    root = resolve_data_root(args.data); frame = pd.read_csv(args.submission, dtype={"item_id": str})
    expected_columns = ["item_id", *SUBMISSION_COLUMNS]
    assert frame.columns.tolist() == expected_columns, (frame.columns.tolist(), expected_columns)
    assert not frame.isna().any().any(), "Submission contains missing values"
    assert frame.item_id.is_unique, "item_id must be unique"
    expected_ids = set(build_file_index(resolve_split_dir(root, "test"), ".png"))
    assert set(frame.item_id) == expected_ids, "Submission/test item mismatch"
    assert frame[SUBMISSION_COLUMNS].isin([0, 1]).all().all(), "Predictions must be binary"
    print(f"VALID: {len(frame)} rows; rates={frame[SUBMISSION_COLUMNS].mean().round(4).to_dict()}")


if __name__ == "__main__": main()
