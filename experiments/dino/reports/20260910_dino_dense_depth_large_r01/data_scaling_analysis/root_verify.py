"""Independent fixed-recipe and manual-score verification of the scaling analysis."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.block_calibration_v2 import apply_block_calibration_v2
from src.config import TARGET_COLUMNS

BASE = Path("experiments/dino/reports")
SMALL = BASE / "20260910_dino_dense_depth_screen_r01"
EXT = BASE / "20260910_dino_dense_depth_extended_r01"
LARGE = BASE / "20260910_dino_dense_depth_large_r01"
OUT = LARGE / "data_scaling_analysis"


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def manual(y, b):
    assert np.isin(b, [0, 1]).all()
    tp = ((y == 1) & (b == 1)).sum(0)
    fp = ((y == 0) & (b == 1)).sum(0)
    fn = ((y == 1) & (b == 0)).sum(0)
    den = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, den, out=np.zeros(11), where=den > 0)
    support = y[:, :10].sum(0)
    contributions = np.r_[10 * f1[:10] * support / support.sum(), 10 * f1[10]]
    return float(contributions.sum()), contributions


def main():
    analysis = json.loads((OUT / "results.json").read_text())
    for path, expected in analysis["inputs"].items():
        assert sha(path) == expected, path
    for item in analysis["lineage"].values():
        if "path" in item:
            assert sha(item["path"]) == item["sha256"]
        else:
            for kind in ("small", "extended"):
                assert sha(item[kind]) == item[kind + "_sha256"]
    parts = json.loads(Path("experiments/siglip/reports/siglip_quality_rank_control/manifest.json").read_text())["parts"]
    train = set(parts["train"]["ids"])
    cal = parts["calibration"]["ids"]
    table = pd.read_csv("data/AIC_data/train.csv", dtype={"item_id": str}).set_index("item_id")
    assert table.index.is_unique
    old_records = json.loads((SMALL / "results.json").read_text())["records"]
    new_records = json.loads((LARGE / "results.json").read_text())["records"]
    verified = []
    for row in analysis["records"]:
        seed, depth = row["seed"], row["depth"]
        arm = f"depth{depth}_seed{seed}"
        old = read(SMALL / (arm + "_predictions.npz"))
        extended = read(EXT / (arm + "_predictions.npz"))
        new = read(LARGE / (arm + "_predictions.npz"))
        new_ids = new["item_id"].astype(str).tolist()
        held = new_ids[500:]
        assert len(held) == len(set(held)) == 3003
        assert set(new_ids[:500]) == set(cal)
        assert not (set(held) & (train | set(cal)))
        large_train = set(table.index) - set(new_ids)
        assert len(large_train) == 5461 and train.issubset(large_train)
        for data, folder in ((old, SMALL), (extended, SMALL), (new, LARGE)):
            p = data["probability"]
            assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
            recipe = json.loads((folder / (arm + "_calibration.json")).read_text())
            assert np.array_equal(apply_block_calibration_v2(p, p[:, :10], recipe), data["prediction"])
        old_ids = np.concatenate([old["item_id"], extended["item_id"]]).astype(str)
        assert len(old_ids) == len(set(old_ids)) == 7411
        assert set(old_ids) == set(table.index) - train
        loc = pd.Index(old_ids).get_indexer(held)
        assert (loc >= 0).all()
        y = table.loc[held, TARGET_COLUMNS].to_numpy(dtype=np.int8)
        assert np.isin(y, [0, 1]).all()
        old_score, old_contrib = manual(y, np.concatenate([old["prediction"], extended["prediction"]])[loc])
        new_score, new_contrib = manual(y, new["prediction"][500:])
        assert abs(old_score - row["old_train1553"]["score"]["score"]) <= 1e-12
        assert abs(new_score - row["large_train5461"]["score"]["score"]) <= 1e-12
        delta = row["large_minus_old"]
        assert abs(new_score - old_score - delta["score_delta"]) <= 1e-12
        assert np.allclose(new_contrib - old_contrib, delta["score_contribution_delta"], rtol=0, atol=1e-12)
        old_rec = next(item for item in old_records if item["arm"] == arm)
        new_rec = next(item for item in new_records if item["arm"] == arm)
        assert old_rec["updates"] == {"successful": 585, "skipped": 0}
        assert new_rec["updates"] == {"successful": 2049, "skipped": 0}
        verified.append({"arm": arm, "all_three_binary_recipe_replays_exact": True,
                         "old_manual_score": old_score, "new_manual_score": new_score,
                         "delta": new_score - old_score, "calibration_order_equal": new_ids[:500] == cal})
    result = {"status": "passed", "analysis_result_sha256": sha(OUT / "results.json"),
              "source_sha256": sha(__file__), "records": verified,
              "calibration_sets_identical": True, "historical_train_subset_of_larger_train": True,
              "correction": "The source analysis limitations[0] incorrectly says calibration IDs differ. Actual same500 calibration sets verified here; source artifact retained unchanged.",
              "scope": "Saved binary/recipe and independent NumPy metric replay. No new model inference or calibration; no independent GPU replay of historical models."}
    (OUT / "root_verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
