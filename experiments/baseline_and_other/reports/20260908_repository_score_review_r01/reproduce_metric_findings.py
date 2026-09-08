"""Reproduce the quality-AP reporting mismatch from immutable blend artifacts."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from scripts.evaluate_image_candidate import calibration_splits
from scripts.production_new_signals_blend_v2 import block_raw, load_csv
from src.config import TARGET_COLUMNS
from src.metrics import enforce_quality_consistency


def main():
    source = Path("experiments/ensembles/reports/20260908_production_new_signals_blend_r02")
    config = json.loads((source / "config.json").read_text())
    results = json.loads((source / "results.json").read_text())
    labels = pd.read_csv(config["labels"], dtype={"item_id": str}).set_index("item_id")
    folds = pd.read_csv(config["folds"], dtype={"item_id": str}).set_index("item_id")
    ids = labels.index[folds.loc[labels.index, "fold"].to_numpy() == 0]
    truth = labels.loc[ids, TARGET_COLUMNS].to_numpy(np.int8)
    splits = calibration_splits(truth)
    old = [load_csv(path, ids) for path in config["validation_sources"]]
    qbase = .5 * old[0] + .5 * old[1]
    dbase = .45 * old[0][:, :10] + .45 * old[1][:, :10] + .1 * old[2][:, :10]
    package = np.load(config["signals"], allow_pickle=False)
    positions = pd.Index(package["item_id"].astype(str)).get_indexer(ids)
    surface = .5 * package["surface_oof_42"][positions] + .5 * package["surface_oof_43"][positions]
    paqa = package["paqa_oof"][positions]
    rows = []
    for record in results["fixed_and_nested_records"]:
        if record["name"] in ("baseline", "nested"):
            continue
        source_name = record["source"]
        qexpert = surface if source_name == "surface" else paqa
        dexpert = surface
        if source_name == "mixed":
            qexpert = paqa
        if source_name == "zero":
            dexpert = .5 * package["zero_oof_42"][positions] + .5 * package["zero_oof_43"][positions]
        quality, _ = block_raw(qbase, dbase, qexpert, dexpert, record["qweight"], record["dweight"])
        reconciled = np.empty(len(truth), dtype=np.float64)
        for split_record, (_, held) in zip(record["recipes"], splits):
            recipe = split_record["recipe"]
            reconciled[held] = enforce_quality_consistency(
                quality[held], recipe["quality_alpha"], recipe["quality_rule"]
            )[:, -1]
        direct = record["per_label"][TARGET_COLUMNS[-1]]["AP"]
        actual = float(average_precision_score(truth[:, -1], reconciled))
        rows.append({"arm": record["name"], "reported_direct_quality_ap": direct,
                     "reconciled_decision_score_ap": actual, "difference": actual - direct})
    output = Path(__file__).with_name("metric_findings.json")
    output.write_text(json.dumps({"status": "reproduced", "source_run": str(source), "rows": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
