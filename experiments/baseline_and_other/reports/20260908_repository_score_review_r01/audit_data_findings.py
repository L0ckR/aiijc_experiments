#!/usr/bin/env python3
"""Bounded CPU-only reproduction for repository score-review input findings."""
from __future__ import annotations

import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path

import pandas as pd
from PIL import Image

from src.data import MultiViewDataset
from src.paths import build_file_index


ROOT = Path(__file__).resolve().parents[4]


def csv_ids(path: Path) -> list[str]:
    frame = pd.read_csv(path, dtype={"item_id": str})
    if "item_id" not in frame or not frame.item_id.is_unique or frame.item_id.isna().any():
        raise ValueError(f"invalid item_id contract: {path}")
    return frame.item_id.tolist()


def duplicate_stems(directory: Path, suffix: str) -> list[str]:
    count = Counter(path.stem for path in directory.rglob(f"*{suffix}") if not path.stem.endswith("-checkpoint"))
    return sorted(key for key, value in count.items() if value > 1)


def synthetic_reproductions() -> dict:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        (root / "a").mkdir(); (root / "b").mkdir()
        Image.new("RGB", (3, 2), (255, 0, 0)).save(root / "a" / "same.png")
        Image.new("RGB", (3, 2), (0, 255, 0)).save(root / "b" / "same.png")
        index = build_file_index(root, ".png")
        duplicate = {"returned_count": len(index), "chosen_relative_path": index["same"].relative_to(root).as_posix()}

        image = root / "present.png"; Image.new("RGB", (6, 1)).save(image)
        dataset = MultiViewDataset(
            pd.DataFrame({"item_id": ["present", "missing_geometry"]}),
            {"present": image, "missing_geometry": image},
            pd.DataFrame({"item_id": ["present"], "f": [7.0]}),
            train=False,
        )
        missing = {"present_row": dataset.geometry[0].tolist(), "missing_geometry_row": dataset.geometry[1].tolist()}
    return {"duplicate_stem_overwrite": duplicate, "missing_geometry_zero_fill": missing}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    data = ROOT / "data"; raw = data / "AIC_data"
    test_ids = csv_ids(data / "test.csv")
    tables = {name: csv_ids(raw / f"test_{name}.csv") for name in ("features", "topology", "stat_v1")}
    evidence = {
        "status": "PASS",
        "scope": "CPU-only synthetic fixtures plus ID/path-name checks; no model fit or score",
        "synthetic": synthetic_reproductions(),
        "current_data": {
            "test_id_count": len(test_ids),
            "test_tables_match_authoritative_set": {name: set(ids) == set(test_ids) for name, ids in tables.items()},
            "raw_duplicate_stems": {
                "train_png": duplicate_stems(raw / "train", ".png"),
                "train_npz": duplicate_stems(raw / "train", ".npz"),
                "test_png": duplicate_stems(raw / "test", ".png"),
                "test_npz": duplicate_stems(raw / "test", ".npz"),
            },
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
