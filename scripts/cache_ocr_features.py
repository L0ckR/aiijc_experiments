"""Extract fixed Tesseract aggregate features for an existing split manifest."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from ocr_textness_probe import measure


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    output = Path(cfg["output"])
    if output.exists():
        raise FileExistsError("Fresh cache path required")
    package = np.load(cfg["ids_npz"])
    ids = package["ids"].astype(str)
    def extract(item_id: str) -> list[float]:
        values = measure(Path(cfg["binary"]), Path(cfg["renders"]) / f"{item_id}.png", Path(cfg["tessdata"]))
        return [values[name] for name in ("word_count", "character_count", "mean_confidence", "word_area")]

    raw = []
    with ThreadPoolExecutor(max_workers=int(cfg.get("workers", 4))) as pool:
        for index, values in enumerate(pool.map(extract, ids), start=1):
            raw.append(values)
            if index % 100 == 0:
                print(f"PROGRESS {index}/{len(ids)}", flush=True)
    result = np.asarray(raw, dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError("non-finite OCR feature")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, ids=ids, raw=result, feature_names=np.asarray(["word_count", "character_count", "mean_confidence", "word_area"]))
    print(json.dumps({"rows": len(ids), "features": result.shape[1]}), flush=True)


if __name__ == "__main__":
    main()
