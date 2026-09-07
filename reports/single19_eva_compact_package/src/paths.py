from __future__ import annotations

from pathlib import Path


def resolve_data_root(path: str | Path) -> Path:
    path = Path(path)
    if (path / "train.csv").exists():
        try:
            import pandas as pd
            columns = set(pd.read_csv(path / "train.csv", nrows=1).columns)
            if "OUTPUT:quality" in columns:
                return path
        except Exception:
            pass
    matches = list(path.rglob("train.csv"))
    output_matches = [m for m in matches if "OUTPUT:quality" in set(__import__("pandas").read_csv(m, nrows=1).columns)]
    candidates = output_matches if output_matches else matches
    if len(candidates) != 1:
        raise FileNotFoundError(f"Expected exactly one train.csv under {path}, found {len(matches)}")
    return candidates[0].parent


def resolve_split_dir(data_root: str | Path, split: str) -> Path:
    root = Path(data_root)
    direct = root / split
    if direct.is_dir() and next(direct.rglob("*.png"), None): return direct
    candidates = [p for p in root.rglob(split) if p.is_dir() and next(p.rglob("*.png"), None)]
    if len(candidates) != 1:
        raise FileNotFoundError(f"Expected one populated {split}/ under {root}, found {candidates}")
    return candidates[0]


def build_file_index(split_dir: str | Path, suffix: str) -> dict[str, Path]:
    return {p.stem: p for p in Path(split_dir).rglob(f"*{suffix}") if not p.stem.endswith("-checkpoint")}
