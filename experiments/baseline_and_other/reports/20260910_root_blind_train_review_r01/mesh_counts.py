"""Post-unblind descriptive counts; no geometry changes or model fitting."""
import hashlib
import json
from pathlib import Path

import numpy as np

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[3]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    config = json.loads((RUN / "mesh_counts_config.json").read_text())
    for path, expected in config["input_sha256"].items():
        assert sha(ROOT / path) == expected, path
    records = []
    for entry in config["inputs"]:
        with np.load(ROOT / entry["path"], allow_pickle=False) as z:
            v, f = z["vertices"], z["faces"]
            assert v.ndim == f.ndim == 2 and v.shape[1] == f.shape[1] == 3
            assert np.isfinite(v).all() and f.dtype.kind in "iu"
            assert f.min() >= 0 and f.max() < len(v)
            records.append({"review_id": entry["review_id"], "item_id": entry["item_id"],
                            "vertices": len(v), "triangles": len(f),
                            "source_sha256": sha(ROOT / entry["path"])})
    result = {"role": "Post-unblind raw mesh counts on 24 selected cases, not a defect detector or model feature attribution",
              "preprocessing": "none; original indexed vertices/faces, no welding, repair, resampling or normalization",
              "records": records, "code_sha256": sha(Path(__file__)),
              "config_sha256": sha(RUN / "mesh_counts_config.json")}
    with (RUN / "mesh_counts.json").open("x") as out:
        json.dump(result, out, ensure_ascii=False, indent=2)
        out.write("\n")
    print("PASS: 24 raw mesh counts, all indices/finite vertices verified; no defect score computed")


if __name__ == "__main__":
    main()
