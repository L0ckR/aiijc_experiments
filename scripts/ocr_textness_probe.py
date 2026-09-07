"""Small real-OCR descriptive gate for abstract/text-like rendered scenes."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def stable_take(ids: list[str], count: int, salt: str) -> list[str]:
    return sorted(ids, key=lambda x: hashlib.sha256(f"{salt}:{x}".encode()).hexdigest())[:count]


def measure(binary: Path, image: Path, tessdata: Path) -> dict[str, float]:
    env = dict(os.environ, TESSDATA_PREFIX=str(tessdata), LD_LIBRARY_PATH="/tmp/ai_challenge_ocr_prefix/usr/lib/x86_64-linux-gnu")
    proc = subprocess.run([str(binary), str(image), "stdout", "--psm", "11", "tsv"], text=True, capture_output=True, check=True, env=env)
    records = []
    for line in proc.stdout.splitlines()[1:]:
        fields = line.split("\t")
        if len(fields) != 12:
            continue
        try:
            confidence = float(fields[10])
            width, height = float(fields[8]), float(fields[9])
        except ValueError:
            continue
        text = fields[11].strip()
        if text and confidence >= 0:
            records.append((text, confidence, width * height))
    return {
        "word_count": float(len(records)),
        "character_count": float(sum(len(x[0]) for x in records)),
        "mean_confidence": float(np.mean([x[1] for x in records])) if records else 0.0,
        "word_area": float(sum(x[2] for x in records)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    out = Path(cfg["output"])
    if (out / "results.json").exists():
        raise FileExistsError("Fresh output path required")
    labels = pd.read_csv(cfg["labels"], dtype={"item_id": str}).set_index("item_id")
    folds = pd.read_csv(cfg["folds"], dtype={"item_id": str}).set_index("item_id")
    frame = labels.join(folds)
    allowed = frame["fold"] != 0
    positives = stable_take(frame.index[allowed & (frame["OUTPUT:abstract"] == 1)].tolist(), cfg["rows_per_class"], "abstract")
    negatives = stable_take(frame.index[allowed & (frame["OUTPUT:abstract"] == 0)].tolist(), cfg["rows_per_class"], "nonabstract")
    binary, tessdata = Path(cfg["binary"]), Path(cfg["tessdata"])
    rows = []
    for item_id, label in [(x, 1) for x in positives] + [(x, 0) for x in negatives]:
        item = {"item_id": item_id, "abstract": label}
        try:
            item.update(measure(binary, Path(cfg["renders"]) / f"{item_id}.png", tessdata))
            item["error"] = ""
        except subprocess.CalledProcessError as exc:
            item.update({"word_count": np.nan, "character_count": np.nan, "mean_confidence": np.nan, "word_area": np.nan, "error": exc.stderr[-300:]})
        rows.append(item)
        print(f"PROGRESS {len(rows)}/{2 * cfg['rows_per_class']}", flush=True)
    table = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "per_render.csv", index=False)
    valid = table.dropna()
    diagnostics = []
    for name in ["word_count", "character_count", "mean_confidence", "word_area"]:
        auc = roc_auc_score(valid.abstract, valid[name])
        direction = 1 if auc >= .5 else -1
        diagnostics.append({"feature": name, "oriented_auc": float(max(auc, 1 - auc)), "direction": direction, "oriented_ap": float(average_precision_score(valid.abstract, direction * valid[name]))})
    result = {"status": "completed_real_ocr_probe", "selected": {"abstract": len(positives), "nonabstract": len(negatives)}, "completed": len(valid), "failures": int(table.isna().any(axis=1).sum()), "best": max(diagnostics, key=lambda x: x["oriented_auc"]), "all_features": diagnostics, "limitations": "Small label-stratified descriptive OCR gate; no trained head, F1, challenge score, or semantic-prompt claim."}
    (out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
