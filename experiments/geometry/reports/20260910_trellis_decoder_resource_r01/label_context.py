"""Post-forward descriptive labels for fixed resource cases, without fitting."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import pandas as pd

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[3]

def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def main():
    cfg = json.loads((ROOT / "experiments/siglip/reports/20260910_nested_stack7_distill_r01/config.json").read_text())
    labels_path = ROOT / cfg["labels"]
    registration = {"registered_at": datetime.now(timezone.utc).isoformat(),
                    "scope": "Descriptive official train-label lookup after both resource forwards and fixed-case replay completed; no fit, calibration, threshold choice, or competition score",
                    "source_sha256": sha(__file__), "labels_path": str(labels_path), "labels_sha256": sha(labels_path),
                    "comparison_sha256": sha(RUN / "comparison.json")}
    registration_path = RUN / "label_context_registration.json"
    if registration_path.exists():
        raise FileExistsError("label-context stage already registered")
    registration_path.write_text(json.dumps(registration, indent=2) + "\n")
    comparison = json.loads((RUN / "comparison.json").read_text())
    assert comparison["status"] == "passed" and comparison["all16_binary_reconstructions_exact"]
    table = pd.read_csv(labels_path, dtype={"item_id": str}).set_index("item_id")
    columns = [c for c in table.columns if c.startswith("OUTPUT:")]
    assert len(columns) == 11 and "OUTPUT:quality" in columns
    rows = []
    for resource_row in comparison["rows"]:
        label = table.loc[resource_row["id"], columns]
        assert label.isin([0, 1]).all()
        defects = [c.removeprefix("OUTPUT:") for c in columns if c != "OUTPUT:quality" and label[c] == 1]
        rows.append({"id": resource_row["id"], "quality": int(label["OUTPUT:quality"]),
                     "defects": defects, "binary_residual_cells": resource_row["false_removals"] + resource_row["false_additions"]})
    result = {"status": "completed", "registration": registration, "rows": rows,
              "quality_counts": {str(i): sum(r["quality"] == i for r in rows) for i in (0, 1)},
              "defect_support": {c.removeprefix("OUTPUT:"): sum(c.removeprefix("OUTPUT:") in r["defects"] for r in rows) for c in columns if c != "OUTPUT:quality"},
              "limitations": "Face-rank resource sample, not representative score evaluation. Exact binary residual has no variation on these cases; decoder confidence statistics and other 3D methods remain untested."}
    assert sha(labels_path) == registration["labels_sha256"] and sha(RUN / "comparison.json") == registration["comparison_sha256"]
    (RUN / "label_context.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("status", "quality_counts", "defect_support")}))

if __name__ == "__main__":
    main()
