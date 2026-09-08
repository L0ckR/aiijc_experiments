"""Strict raw-file indexing for new, versioned inference paths.

The historical :mod:`src.paths` API remains immutable for pinned runs.  New
callers must reject duplicate item-ID stems instead of silently selecting one.
"""
from __future__ import annotations

from pathlib import Path


def build_file_index_strict(split_dir: str | Path, suffix: str) -> dict[str, Path]:
    """Return a deterministic stem-to-path mapping and reject collisions."""
    root = Path(split_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"input directory does not exist: {root}")
    index: dict[str, Path] = {}
    for path in sorted(root.rglob(f"*{suffix}")):
        if not path.is_file() or path.stem.endswith("-checkpoint"):
            continue
        item_id = path.stem
        if item_id in index:
            raise ValueError(f"duplicate {suffix} item_id stem {item_id!r}: {index[item_id]} and {path}")
        index[item_id] = path
    return index
