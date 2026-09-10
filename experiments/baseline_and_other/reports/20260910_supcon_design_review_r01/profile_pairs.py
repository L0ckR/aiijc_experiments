"""Training-only availability of cross-object positives for the fixed SupCon design."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import TARGET_COLUMNS

REPORT = Path(__file__).resolve().parent
MANIFEST = Path("experiments/siglip/reports/siglip_quality_rank_control/manifest.json")
LABELS = Path("data/AIC_data/train.csv")
ORDERS = Path("experiments/dino/reports/20260910_pointnext_local_head_r01/output")


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    ids = json.loads(MANIFEST.read_text())["parts"]["train"]["ids"]
    assert len(ids) == len(set(ids)) == 1553
    tab = pd.read_csv(LABELS, dtype={"item_id": str})
    # Keep only training objects before extracting any target array.
    tab = tab.loc[tab.item_id.isin(ids)].set_index("item_id").loc[ids]
    y = tab[TARGET_COLUMNS].to_numpy(dtype=np.int8)
    assert y.shape == (1553, 11) and np.isin(y, [0, 1]).all()
    assert np.array_equal(y[:, 10], (y[:, :10].sum(1) == 0).astype(np.int8))
    profiles = ["".join(map(str, row.tolist())) for row in y]
    counts = Counter(profiles)
    results = {}
    for seed in (42, 43):
        absent = np.zeros(11, dtype=np.int64)
        total = np.zeros(11, dtype=np.int64)
        absent_all = total_all = 0
        with np.load(ORDERS / f"seed{seed}_orders.npz", allow_pickle=False) as orders:
            assert set(orders.files) == {f"epoch{epoch}" for epoch in range(1, 41)}
            for epoch in range(1, 41):
                order = orders[f"epoch{epoch}"]
                assert np.array_equal(np.sort(order), np.arange(1553))
                for off in range(0, len(order), 64):
                    batch = order[off:off + 64]
                    batch_counts = Counter(profiles[index] for index in batch)
                    no_other = np.asarray([batch_counts[profiles[index]] == 1 for index in batch])
                    absent += (y[batch] * no_other[:, None]).sum(0)
                    total += y[batch].sum(0)
                    absent_all += int(no_other.sum())
                    total_all += len(batch)
        results[str(seed)] = {"presentations": total_all,
                              "no_cross_object_positive": absent_all,
                              "fraction_without_cross_object_positive": absent_all / total_all,
                              "by_positive_label": {label: {"presentations": int(total[i]), "without_other_object": int(absent[i]), "fraction": float(absent[i] / total[i])} for i, label in enumerate(TARGET_COLUMNS)}}
    sources = [Path(__file__), MANIFEST, LABELS, Path("src/config.py"), *(ORDERS / f"seed{seed}_orders.npz" for seed in (42, 43))]
    result = {"status": "completed_training_only_analysis", "rows": 1553,
              "profiles": len(counts), "singleton_profiles": sum(value == 1 for value in counts.values()),
              "profile_counts": dict(sorted(counts.items(), key=lambda item: (-item[1], item[0]))),
              "seeds": results, "source_sha256": {str(path): sha(path) for path in sources},
              "limits": "Training labels only. Cross-object positives are not guaranteed for rare profiles; every SupCon anchor still has its own second dropout forward. No held labels, model fitting or score."}
    (REPORT / "profile_pairs.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in ("status", "rows", "profiles", "singleton_profiles", "seeds")}, indent=2))


if __name__ == "__main__":
    main()
