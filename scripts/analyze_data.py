from __future__ import annotations

import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from src.config import ARTEFACT_COLUMNS, TARGET_COLUMNS
from src.paths import resolve_data_root


def main():
    p = argparse.ArgumentParser(); p.add_argument("--data", default="data"); p.add_argument("--out", default="reports"); args = p.parse_args()
    root, out = resolve_data_root(args.data), Path(args.out); out.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(root / "train.csv", dtype={"item_id": str}); labels = train[TARGET_COLUMNS].astype(int)
    summary = pd.DataFrame({"positive": labels.sum(), "prevalence": labels.mean()})
    summary.index.name = "label"; summary.to_csv(out / "label_summary.csv")
    labels[ARTEFACT_COLUMNS].corr().to_csv(out / "label_correlations.csv")
    pd.DataFrame(labels[ARTEFACT_COLUMNS].T @ labels[ARTEFACT_COLUMNS], index=ARTEFACT_COLUMNS, columns=ARTEFACT_COLUMNS).to_csv(out / "label_cooccurrence.csv")
    defect_count = labels[ARTEFACT_COLUMNS].sum(1)
    consistency = (labels["OUTPUT:quality"] == (defect_count == 0)).mean()
    print(summary); print("defects_per_item=", defect_count.value_counts().sort_index().to_dict())
    print(f"quality invariant consistency={consistency:.6f}, duplicate item_ids={train.item_id.duplicated().sum()}")


if __name__ == "__main__": main()
