"""Fail-closed ID contracts for new inference and validation paths."""
from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd


def read_item_ids(path: str | Path) -> list[str]:
    """Read one CSV's nonempty, unique ``item_id`` values without reordering."""
    path = Path(path)
    with path.open(newline="", encoding="utf-8-sig") as stream:
        header = next(csv.reader(stream), None)
    if not header or len(header) != len(set(header)):
        raise ValueError(f"CSV header must be nonempty and unique: {path}")
    frame = pd.read_csv(path, dtype={"item_id": str})
    if "item_id" not in frame or len(frame) == 0:
        raise ValueError(f"item_id column is required: {path}")
    ids = frame.item_id.astype("string")
    if ids.isna().any() or (ids.str.strip().str.len() == 0).any() or not ids.is_unique:
        raise ValueError(f"item_id values must be nonempty and unique: {path}")
    return ids.astype(str).tolist()


def authoritative_test_ids(data_path: str | Path, resolved_root: str | Path, override: str | Path | None = None) -> list[str]:
    """Read authoritative IDs and fail if two supplied test lists disagree."""
    if override is not None:
        return read_item_ids(override)
    data_root, organizer_root = Path(data_path), Path(resolved_root)
    candidates: list[Path] = []
    candidate_paths = [data_root / "test.csv", organizer_root / "test.csv"]
    # The repository's organizer root is ``data/AIC_data`` while the official
    # test ID list lives beside it at ``data/test.csv``.  Do not generalize this
    # parent fallback to arbitrary custom roots.
    if organizer_root.name == "AIC_data":
        candidate_paths.append(organizer_root.parent / "test.csv")
    for path in candidate_paths:
        if path.is_file() and path.resolve() not in {item.resolve() for item in candidates}:
            candidates.append(path)
    if not candidates:
        raise FileNotFoundError("Expected test.csv in --data or resolved data root; pass --test-ids explicitly")
    id_lists = [read_item_ids(path) for path in candidates]
    expected = set(id_lists[0])
    if any(set(values) != expected for values in id_lists[1:]):
        raise ValueError(f"conflicting authoritative test ID sets: {[str(path) for path in candidates]}")
    return id_lists[0]


def require_exact_id_coverage(actual_ids, expected_ids, *, name: str) -> None:
    actual = [str(value) for value in actual_ids]
    expected = [str(value) for value in expected_ids]
    if len(actual) != len(set(actual)):
        raise ValueError(f"{name} IDs are not unique")
    if set(actual) != set(expected):
        missing, extra = sorted(set(expected) - set(actual)), sorted(set(actual) - set(expected))
        raise ValueError(f"{name} ID coverage mismatch: missing={len(missing)}, extra={len(extra)}")
