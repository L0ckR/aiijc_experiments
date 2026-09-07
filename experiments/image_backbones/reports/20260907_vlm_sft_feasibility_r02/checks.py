"""Verify the fixed response-only SFT data contract without training."""
import hashlib
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    protocol = json.loads((HERE / "protocol_data.json").read_text())
    manifest_path = ROOT / protocol["sources"]["manifest"]
    labels_path = ROOT / protocol["sources"]["labels"]
    assert sha(manifest_path) == protocol["sources"]["manifest_sha256"]
    assert sha(labels_path) == protocol["sources"]["labels_sha256"]
    manifest = json.loads(manifest_path.read_text())
    parts = manifest["parts"]
    order = protocol["parts"]["order"]
    ids = {name: parts[name]["ids"] for name in order}
    assert {name: len(ids[name]) for name in order} == protocol["parts"]["sizes"]
    assert len(set().union(*map(set, ids.values()))) == protocol["parts"]["total_unique_ids"]
    assert not (set(ids["train"]) & set(ids["calibration"]) or set(ids["train"]) & set(ids["screen"]) or set(ids["calibration"]) & set(ids["screen"]))
    expected = protocol["label_columns_in_csv_order"]
    labels = pd.read_csv(labels_path, dtype={"item_id": str}).set_index("item_id")
    assert [column for column in labels.columns if column.startswith("OUTPUT:")] == expected
    all_ids = sum((ids[name] for name in order), [])
    assert len(all_ids) == len(set(all_ids)) and set(all_ids).issubset(labels.index)
    mapping = protocol["response_targets_canonical"]
    assert [row["label_column"] for row in mapping] == expected
    assert [row["response_key"] for row in mapping] == protocol["response_only"]["target_text_order"]
    assert len(mapping) == 11 and mapping[-1]["response_key"] == "quality_good"
    y = labels.loc[all_ids, [row["label_column"] for row in mapping]]
    assert bool((y.iloc[:, -1].to_numpy() == (y.iloc[:, :-1].sum(axis=1).to_numpy() == 0)).all())
    smoke = protocol["deterministic_smoke"]["ids_in_manifest_order"]
    assert len(smoke) == protocol["deterministic_smoke"]["count"]
    assert smoke == ids["train"][:len(smoke)]
    assert set(smoke).isdisjoint(ids["calibration"]) and set(smoke).isdisjoint(ids["screen"])
    print("PASS: fixed 1553/500/1021 split, label order, response mapping, and descriptive quality contract")

if __name__ == "__main__":
    main()
