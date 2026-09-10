#!/usr/bin/env python3
"""Create a fresh, blinded 24-control train-image review packet."""

from __future__ import annotations

import csv
import hashlib
import json
import random
import shutil
from pathlib import Path

from PIL import Image, ImageDraw


RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[3]
TARGETS = (
    "abstract", "artifacts", "intersection", "lowpoly", "noisy", "open",
    "partial", "scale", "set", "simple", "quality",
)


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_config() -> dict:
    path = RUN / "config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    required = {"id", "seed", "train_labels", "train_root", "exclude_mapping", "asset_output", "sample", "annotation", "input_sha256"}
    if set(config) != required or config["id"] != RUN.name:
        raise ValueError("invalid run config schema or run id")
    if type(config["seed"]) is not int:
        raise ValueError("seed must be an integer")
    for relative, expected in config["input_sha256"].items():
        if not isinstance(relative, str) or not isinstance(expected, str) or sha256(ROOT / relative) != expected:
            raise ValueError(f"input drift: {relative}")
    return config


def load_previous_control_ids(path: Path) -> set[str]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError("previous selection mapping must be a list")
    controls = [row for row in rows if isinstance(row, dict) and row.get("split") == "train"]
    ids = {row.get("item_id") for row in controls}
    if len(controls) != 24 or len(ids) != 24 or any(not isinstance(item_id, str) for item_id in ids):
        raise ValueError("previous mapping must provide exactly 24 unique train-control IDs")
    return ids


def create_packet(config: dict) -> dict:
    asset_root = ROOT / config["asset_output"]
    outputs = [RUN / "blind_assignments.json", RUN / "hidden_mapping.json", RUN / "preparation.json"]
    if asset_root.exists() or any(path.exists() for path in outputs):
        raise FileExistsError("refusing to overwrite blind packet assets or metadata")
    labels_path = ROOT / config["train_labels"]
    with labels_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["item_id", *TARGETS]:
            raise ValueError("unexpected train label header")
        labels = list(reader)
    if len({row["item_id"] for row in labels}) != len(labels):
        raise ValueError("duplicate train item_id")
    excluded = load_previous_control_ids(ROOT / config["exclude_mapping"])
    candidates = {"good": [], "low": []}
    for row in labels:
        if row["item_id"] in excluded:
            continue
        if row["quality"] == "1":
            candidates["good"].append(row)
        elif row["quality"] == "0":
            candidates["low"].append(row)
        else:
            raise ValueError("train quality must be binary")
    sample = config["sample"]
    if set(sample) != {"good", "low", "within_quality", "exclude", "order"}:
        raise ValueError("invalid sampling schema")
    wanted = {group: sample[group] for group in ("good", "low")}
    if any(type(count) is not int or count <= 0 for count in wanted.values()):
        raise ValueError("sample sizes must be positive integers")
    rng = random.Random(config["seed"])
    chosen: list[dict] = []
    for group in ("good", "low"):
        pool = sorted(candidates[group], key=lambda row: row["item_id"])
        if len(pool) < wanted[group]:
            raise ValueError(f"insufficient {group} train candidates after exclusion")
        chosen.extend(rng.sample(pool, wanted[group]))
    if len({row["item_id"] for row in chosen}) != sum(wanted.values()):
        raise ValueError("sample unexpectedly contains a duplicate")
    rng.shuffle(chosen)

    asset_root.mkdir(parents=True)
    full_root = asset_root / "full_images"
    pages_root = asset_root / "pages"
    full_root.mkdir()
    pages_root.mkdir()
    mapping: list[dict] = []
    for number, row in enumerate(chosen, start=1):
        review_id = f"R{number:03d}"
        source = ROOT / config["train_root"] / f"{row['item_id']}.png"
        if not source.is_file():
            raise FileNotFoundError(f"missing selected train image for blind packet")
        with Image.open(source) as image:
            if image.format != "PNG" or image.size != (1536, 1024):
                raise ValueError("selected image is not a 1536x1024 PNG")
        copied = full_root / f"{review_id}.png"
        shutil.copy2(source, copied)
        mapping.append({
            "review_id": review_id,
            "item_id": row["item_id"],
            "labels": {target: row[target] for target in TARGETS},
            "source_sha256": sha256(source),
        })

    pages = []
    for offset in range(0, len(mapping), 4):
        group = mapping[offset:offset + 4]
        page = Image.new("RGB", (1536, 1090), "white")
        draw = ImageDraw.Draw(page)
        for position, item in enumerate(group):
            with Image.open(full_root / f"{item['review_id']}.png") as source:
                thumbnail = source.resize((768, 512), Image.Resampling.LANCZOS)
            x, y = (position % 2) * 768, (position // 2) * 545
            page.paste(thumbnail, (x, y + 28))
            draw.text((x + 8, y + 6), f"Review {item['review_id']}", fill="black")
        page_path = pages_root / f"page_{offset // 4 + 1:03d}.png"
        page.save(page_path)
        pages.append({
            "path": str(page_path.relative_to(ROOT)),
            "review_ids": [item["review_id"] for item in group],
        })

    assignment = {
        "pages": pages,
        "full_images": {
            item["review_id"]: str((full_root / f"{item['review_id']}.png").relative_to(ROOT))
            for item in mapping
        },
    }
    hidden = {
        "kind": "frozen_hidden_train_control_mapping",
        "reviewer_must_not_read_before_annotation_freeze": True,
        "rows": mapping,
        "provenance": {
            "config_sha256": sha256(RUN / "config.json"),
            "prepare_sha256": sha256(Path(__file__)),
            "train_labels_sha256": sha256(labels_path),
            "prior_mapping_sha256": sha256(ROOT / config["exclude_mapping"]),
            "selection_seed": config["seed"],
        },
    }
    (RUN / "blind_assignments.json").write_text(json.dumps(assignment, indent=2) + "\n", encoding="utf-8")
    (RUN / "hidden_mapping.json").write_text(json.dumps(hidden, indent=2) + "\n", encoding="utf-8")
    preparation = {
        "execution_status": "completed",
        "blind_rows": len(mapping),
        "contact_pages": len(pages),
        "full_images": len(mapping),
        "assignment_path": str((RUN / "blind_assignments.json").relative_to(ROOT)),
        "page_paths": [entry["path"] for entry in pages],
        "config_sha256": sha256(RUN / "config.json"),
        "prepare_sha256": sha256(Path(__file__)),
        "hidden_mapping_sha256": sha256(RUN / "hidden_mapping.json"),
        "blindness": "Visible assignment and pages contain only R review IDs and asset paths; source IDs, labels, sample groups, and model outputs are confined to hidden_mapping.json.",
    }
    (RUN / "preparation.json").write_text(json.dumps(preparation, indent=2) + "\n", encoding="utf-8")
    return preparation


def main() -> None:
    print(json.dumps(create_packet(load_config()), ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
