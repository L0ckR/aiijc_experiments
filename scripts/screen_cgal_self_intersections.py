"""Small exact-CGAL self-intersection feasibility screen on raw mesh NPZ files."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.paths import build_file_index, resolve_split_dir


def stable_take(ids: list[str], count: int, salt: str) -> list[str]:
    return sorted(ids, key=lambda x: hashlib.sha256(f"{salt}:{x}".encode()).hexdigest())[:count]


def write_off(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    with path.open("w", encoding="ascii") as stream:
        stream.write(f"OFF\n{len(vertices)} {len(faces)} 0\n")
        for x, y, z in np.asarray(vertices, dtype=np.float64):
            stream.write(f"{x:.17g} {y:.17g} {z:.17g}\n")
        for a, b, c in np.asarray(faces, dtype=np.int64):
            stream.write(f"3 {a} {b} {c}\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    output = Path(cfg["output"])
    if (output / "results.json").exists():
        raise FileExistsError("Fresh output path required")
    labels = pd.read_csv(cfg["labels"], dtype={"item_id": str}).set_index("item_id")
    folds = pd.read_csv(cfg["folds"], dtype={"item_id": str}).set_index("item_id")
    geom = pd.read_csv(cfg["geometry"], dtype={"item_id": str}).set_index("item_id")
    frame = labels.join(folds).join(geom[["log_faces"]])
    allowed = (frame["fold"] != 0) & (np.expm1(frame["log_faces"]) <= cfg["max_faces"])
    pos = stable_take(frame.index[allowed & (frame["OUTPUT:intersection"] == 1)].tolist(), cfg["rows_per_class"], "intersection")
    neg = stable_take(frame.index[allowed & (frame["OUTPUT:intersection"] == 0)].tolist(), cfg["rows_per_class"], "nonintersection")
    if len(pos) != cfg["rows_per_class"] or len(neg) != cfg["rows_per_class"]:
        raise ValueError("insufficient selected rows")
    index = build_file_index(resolve_split_dir(Path(cfg["data"]), "train"), ".npz")
    binary = Path(cfg["binary"])
    rows = []
    with tempfile.TemporaryDirectory(prefix="cgal_off_") as temp:
        off = Path(temp) / "mesh.off"
        for item_id in pos + neg:
            with np.load(index[item_id], allow_pickle=False) as mesh:
                write_off(off, mesh["vertices"], mesh["faces"])
            proc = subprocess.run([str(binary), str(off)], text=True, capture_output=True, check=False)
            record = {"item_id": item_id, "label": int(frame.loc[item_id, "OUTPUT:intersection"]), "returncode": proc.returncode}
            if proc.returncode == 0:
                record.update(json.loads(proc.stdout))
            else:
                record["stderr"] = proc.stderr.strip()
            rows.append(record)
            print(f"PROGRESS {len(rows)}/{len(pos) + len(neg)}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output / "per_mesh.csv", index=False)
    ok = [x for x in rows if x["returncode"] == 0]
    result = {
        "status": "completed_exact_cgal_feasibility",
        "selected": {"intersection": len(pos), "nonintersection": len(neg)},
        "max_faces": cfg["max_faces"],
        "completed": len(ok),
        "failures": len(rows) - len(ok),
        "positive_pair_counts": [x["intersection_pairs"] for x in ok if x["label"] == 1],
        "negative_pair_counts": [x["intersection_pairs"] for x in ok if x["label"] == 0],
        "limitations": "Tiny label-stratified feasibility sample; exact triangle pairs are not a trained expert or score claim.",
    }
    (output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
