#!/usr/bin/env python3
"""Aggregate frozen blinded visual annotations without scoring test labels.

This program is intentionally an offline post-review step.  It validates all
three reviewer files before writing anything, keeps source annotation files
untouched, and emits labels only for the selected test objects.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np


LABELS = (
    "abstract",
    "artifacts",
    "intersection",
    "lowpoly",
    "noisy",
    "open",
    "partial",
    "scale",
    "set",
    "simple",
)
QUALITY = "quality"
REVIEWERS = ("A", "B", "C")
OUTPUT_NAMES = (
    "ai_visual_annotations.csv",
    "ai_visual_annotations.json",
    "control_results.json",
    "duplicate_agreement.json",
    "summary.json",
    "queue_all669.csv",
)


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _value(value: Any, context: str) -> int | None:
    """Accept exactly JSON integer 0/1 or JSON null, never bool/float/string."""
    if value is None:
        return None
    if type(value) is int and value in (0, 1):
        return value
    raise ValueError(f"{context}: expected exact 0, 1, or null; got {value!r}")


def _derived_quality(labels: dict[str, int | None]) -> int | None:
    values = [labels[name] for name in LABELS]
    if any(value == 1 for value in values):
        return 0
    if all(value == 0 for value in values):
        return 1
    return None


def _as_relative_existing(root: Path, value: Any, context: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{context}: expected a non-empty relative path")
    candidate = (root / value).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"{context}: path escapes project root: {value!r}") from exc
    if not candidate.is_file():
        raise FileNotFoundError(f"{context}: reviewed evidence file is missing: {value}")
    return str(candidate.relative_to(root.resolve()))


def _load_assignment(root: Path, run_dir: Path, reviewer: str) -> dict[str, Any]:
    path = run_dir / "blind_assignments" / f"{reviewer}.json"
    payload = _read_json(path)
    if not isinstance(payload, dict) or set(payload) != {"pages", "full_images"}:
        raise ValueError(f"{path}: expected only pages and full_images")
    pages = payload["pages"]
    full_images = payload["full_images"]
    if not isinstance(pages, list) or not isinstance(full_images, dict):
        raise ValueError(f"{path}: invalid pages/full_images")
    review_pages: dict[str, set[str]] = defaultdict(set)
    assigned: list[str] = []
    for index, page in enumerate(pages):
        if not isinstance(page, dict) or set(page) != {"path", "review_ids"}:
            raise ValueError(f"{path}: page {index} has an invalid schema")
        page_path = _as_relative_existing(root, page["path"], f"{path}: page {index}")
        ids = page["review_ids"]
        if not isinstance(ids, list) or not ids or any(not isinstance(x, str) or not x for x in ids):
            raise ValueError(f"{path}: page {index} has invalid review_ids")
        for review_id in ids:
            assigned.append(review_id)
            review_pages[review_id].add(page_path)
    if len(assigned) != len(set(assigned)):
        raise ValueError(f"{path}: review_id repeats within one assignment")
    if set(full_images) != set(assigned):
        raise ValueError(f"{path}: full_images does not exactly cover assigned review_ids")
    normalized_full = {
        review_id: _as_relative_existing(root, image_path, f"{path}: full image {review_id}")
        for review_id, image_path in full_images.items()
    }
    return {
        "reviewer_id": reviewer,
        "ids": tuple(assigned),
        "review_pages": review_pages,
        "full_images": normalized_full,
    }


def _normalise_annotation(
    root: Path,
    annotation_path: Path,
    reviewer: str,
    assignment: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    payload = _read_json(annotation_path)
    if isinstance(payload, dict):
        if set(payload) != {"annotations"}:
            raise ValueError(f"{annotation_path}: object form must contain only annotations")
        payload = payload["annotations"]
    if not isinstance(payload, list):
        raise ValueError(f"{annotation_path}: expected a JSON list or {{'annotations': list}}")

    expected_ids = set(assignment["ids"])
    normalized: dict[str, dict[str, Any]] = {}
    for row_index, row in enumerate(payload):
        prefix = f"{annotation_path}: annotation {row_index}"
        if not isinstance(row, dict):
            raise ValueError(f"{prefix}: expected object")
        required = {"review_id", "labels", "quality", "confidence", "notes", "evidence_pages"}
        if set(row) != required:
            raise ValueError(f"{prefix}: keys must be exactly {sorted(required)}")
        review_id = row["review_id"]
        if not isinstance(review_id, str) or review_id not in expected_ids:
            raise ValueError(f"{prefix}: review_id is not assigned to reviewer {reviewer}")
        if review_id in normalized:
            raise ValueError(f"{prefix}: duplicate review_id {review_id}")
        source_labels = row["labels"]
        if not isinstance(source_labels, dict) or set(source_labels) != set(LABELS):
            raise ValueError(f"{prefix}: labels must contain exactly the ten defect names")
        labels = {name: _value(source_labels[name], f"{prefix}: labels.{name}") for name in LABELS}
        declared_quality = _value(row["quality"], f"{prefix}: quality")
        expected_quality = _derived_quality(labels)
        if declared_quality != expected_quality:
            raise ValueError(
                f"{prefix}: quality={declared_quality!r} conflicts with strict derived quality={expected_quality!r}"
            )
        confidence = row["confidence"]
        if confidence not in {"high", "medium", "low"}:
            raise ValueError(f"{prefix}: confidence must be high, medium, or low")
        if not isinstance(row["notes"], str):
            raise ValueError(f"{prefix}: notes must be a string")
        pages = row["evidence_pages"]
        if not isinstance(pages, list) or not pages or any(not isinstance(p, str) or not p for p in pages):
            raise ValueError(f"{prefix}: evidence_pages must be a non-empty list of paths")
        if len(pages) != len(set(pages)):
            raise ValueError(f"{prefix}: evidence_pages repeats a path")
        allowed = set(assignment["review_pages"][review_id]) | {assignment["full_images"][review_id]}
        evidence = [_as_relative_existing(root, page, f"{prefix}: evidence_pages") for page in pages]
        if not set(evidence) <= allowed:
            raise ValueError(f"{prefix}: evidence page was not assigned for review_id {review_id}")
        normalized[review_id] = {
            "review_id": review_id,
            "reviewer_id": reviewer,
            "labels": labels,
            "quality": expected_quality,
            "confidence": confidence,
            "notes": row["notes"],
            "evidence_pages": evidence,
        }
    found_ids = set(normalized)
    if found_ids != expected_ids:
        missing = sorted(expected_ids - found_ids)
        extra = sorted(found_ids - expected_ids)
        raise ValueError(
            f"{annotation_path}: assignment coverage mismatch; missing={missing[:5]} extra={extra[:5]}"
        )
    return normalized


def _load_mapping(run_dir: Path) -> dict[str, dict[str, Any]]:
    path = run_dir / "selection_mapping.json"
    payload = _read_json(path)
    if not isinstance(payload, list):
        raise ValueError(f"{path}: expected a list")
    result: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(payload):
        if not isinstance(row, dict):
            raise ValueError(f"{path}: row {index} is not an object")
        required = {"review_id", "item_id", "split", "selection_reason", "labels", "source_sha256"}
        if set(row) != required:
            raise ValueError(f"{path}: row {index} schema drift")
        review_id = row["review_id"]
        if not isinstance(review_id, str) or review_id in result:
            raise ValueError(f"{path}: duplicated or invalid review_id at row {index}")
        if row["split"] not in {"test", "train"} or not isinstance(row["item_id"], str):
            raise ValueError(f"{path}: invalid item_id/split at row {index}")
        labels = row["labels"]
        if row["split"] == "test":
            if labels is not None:
                raise ValueError(f"{path}: test row {review_id} unexpectedly has labels")
        else:
            if not isinstance(labels, dict) or set(labels) != {"item_id", *LABELS, QUALITY}:
                raise ValueError(f"{path}: control row {review_id} has invalid labels")
            if labels["item_id"] != row["item_id"]:
                raise ValueError(f"{path}: control row {review_id} item_id mismatch")
            for name in (*LABELS, QUALITY):
                _value(int(labels[name]) if isinstance(labels[name], str) and labels[name] in {"0", "1"} else labels[name],
                       f"{path}: control {review_id} labels.{name}")
        result[review_id] = row
    tests = [row for row in result.values() if row["split"] == "test"]
    controls = [row for row in result.values() if row["split"] == "train"]
    if len(result) != 364 or len(tests) != 340 or len(controls) != 24:
        raise ValueError(f"{path}: expected 364 rows = 340 test + 24 controls")
    if len({row["item_id"] for row in tests}) != 340:
        raise ValueError(f"{path}: test item_ids must be unique")
    return result


def _check_assignment_topology(mapping: dict[str, dict[str, Any]], assignments: dict[str, dict[str, Any]]) -> None:
    assignment_ids = [review_id for assignment in assignments.values() for review_id in assignment["ids"]]
    expected = set(mapping)
    if set(assignment_ids) != expected:
        raise ValueError("blind assignments do not exactly cover selection_mapping review_ids")
    counts = Counter(assignment_ids)
    duplicated = {review_id for review_id, count in counts.items() if count == 2}
    if any(count not in {1, 2} for count in counts.values()) or len(duplicated) != 12:
        raise ValueError("blind assignments must contain exactly 12 two-review duplicates")
    if any(mapping[review_id]["split"] != "test" for review_id in duplicated):
        raise ValueError("only test review_ids may be duplicated")


def _consensus(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("cannot aggregate zero annotations")
    labels: dict[str, int | None] = {}
    for label in LABELS:
        values = [row["labels"][label] for row in rows]
        labels[label] = values[0] if all(value == values[0] for value in values) else None
    evidence = sorted({page for row in rows for page in row["evidence_pages"]})
    sources = [
        {
            "reviewer_id": row["reviewer_id"],
            "confidence": row["confidence"],
            "notes": row["notes"],
            "evidence_pages": row["evidence_pages"],
        }
        for row in sorted(rows, key=lambda row: row["reviewer_id"])
    ]
    return {
        "labels": labels,
        "quality": _derived_quality(labels),
        "reviewer_ids": [row["reviewer_id"] for row in sorted(rows, key=lambda row: row["reviewer_id"])],
        "confidence": {source["reviewer_id"]: source["confidence"] for source in sources},
        "notes": sources,
        "evidence_pages": evidence,
    }


def _truth_labels(mapping_row: dict[str, Any]) -> dict[str, int]:
    raw = mapping_row["labels"]
    if not isinstance(raw, dict):
        raise ValueError(f"control {mapping_row['review_id']} has no known labels")
    values: dict[str, int] = {}
    for label in LABELS:
        value = raw[label]
        if not isinstance(value, str) or value not in {"0", "1"}:
            raise ValueError(f"control {mapping_row['review_id']} truth {label} is not 0/1")
        values[label] = int(value)
    quality = _derived_quality(values)
    if raw.get(QUALITY) != str(quality):
        raise ValueError(f"control {mapping_row['review_id']} truth quality is inconsistent")
    return {**values, QUALITY: quality}  # type: ignore[dict-item]


def _control_metrics(
    mapping: dict[str, dict[str, Any]], consensus: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    controls = [row for row in mapping.values() if row["split"] == "train"]
    per_label: dict[str, dict[str, Any]] = {}
    for label in (*LABELS, QUALITY):
        counts = Counter({"tp": 0, "fp": 0, "fn": 0, "tn": 0, "null_positive": 0, "null_negative": 0})
        for mapping_row in controls:
            review_id = mapping_row["review_id"]
            truth = _truth_labels(mapping_row)[label]
            observed = consensus[review_id]["quality"] if label == QUALITY else consensus[review_id]["labels"][label]
            if observed is None:
                counts["null_positive" if truth == 1 else "null_negative"] += 1
            elif observed == 1 and truth == 1:
                counts["tp"] += 1
            elif observed == 1 and truth == 0:
                counts["fp"] += 1
            elif observed == 0 and truth == 1:
                counts["fn"] += 1
            elif observed == 0 and truth == 0:
                counts["tn"] += 1
            else:
                raise AssertionError("validated binary annotation became invalid")
        answered = counts["tp"] + counts["fp"] + counts["fn"] + counts["tn"]
        per_label[label] = {
            "controls": len(controls),
            "answered": answered,
            "answered_coverage": answered / len(controls),
            **dict(counts),
        }
    return {
        "kind": "blinded_train_control_diagnostics_not_test_metrics",
        "controls": len(controls),
        "per_label": per_label,
        "quality_coverage": per_label[QUALITY]["answered_coverage"],
    }


def _duplicate_agreement(
    source_rows: dict[str, list[dict[str, Any]]]
) -> dict[str, Any]:
    duplicated = {review_id: rows for review_id, rows in source_rows.items() if len(rows) == 2}
    records: list[dict[str, Any]] = []
    total_agreements = 0
    for review_id in sorted(duplicated):
        rows = sorted(duplicated[review_id], key=lambda row: row["reviewer_id"])
        labels = {
            label: rows[0]["labels"][label] == rows[1]["labels"][label]
            for label in LABELS
        }
        labels[QUALITY] = rows[0]["quality"] == rows[1]["quality"]
        total_agreements += sum(labels.values())
        records.append(
            {
                "review_id": review_id,
                "reviewer_ids": [row["reviewer_id"] for row in rows],
                "per_label_exact_agreement": labels,
                "all_ten_defects_agree": all(labels[label] for label in LABELS),
                "all_fields_agree": all(labels.values()),
            }
        )
    fields = len(LABELS) + 1
    return {
        "duplicates": len(records),
        "labels_per_duplicate": fields,
        "exact_agreements": total_agreements,
        "exact_agreement_fraction": total_agreements / (len(records) * fields) if records else None,
        "records": records,
    }


def _read_test_ids(root: Path, relative_path: str) -> list[str]:
    path = root / relative_path
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["item_id"]:
            raise ValueError(f"{path}: expected only item_id header")
        ids = [row["item_id"] for row in reader]
    if len(ids) != 669 or len(set(ids)) != 669 or any(not item_id for item_id in ids):
        raise ValueError(f"{path}: expected 669 unique non-empty item IDs")
    return ids


def _queue_rows(root: Path, config: dict[str, Any], test_reviewed: set[str]) -> list[dict[str, Any]]:
    source_rel = config["prediction_source"]
    expected_hash = config["input_sha256"][source_rel]
    source_path = root / source_rel
    if _sha256(source_path) != expected_hash:
        raise ValueError(f"input drift: {source_rel}")
    test_ids = _read_test_ids(root, config["test_ids"])
    with np.load(source_path, allow_pickle=False) as archive:
        if "item_id" not in archive.files:
            raise ValueError(f"{source_path}: missing item_id")
        source_keys = [key for key in archive.files if key != "item_id"]
        if not source_keys:
            raise ValueError(f"{source_path}: has no prediction sources")
        archive_ids = archive["item_id"].astype(str).tolist()
        matrices = [np.asarray(archive[key]) for key in source_keys]
    if archive_ids != test_ids:
        raise ValueError(f"{source_path}: item_id order differs from data/test.csv")
    stack = np.stack(matrices)
    if stack.ndim != 3 or stack.shape[1:] != (669, 11) or not np.isfinite(stack).all():
        raise ValueError(f"{source_path}: expected finite [sources,669,11] arrays")
    low = stack.min(axis=(0, 2))
    high = stack.max(axis=(0, 2))
    if not test_reviewed <= set(test_ids):
        raise ValueError("selected test IDs are absent from canonical test IDs")
    test_root = config["test_root"]
    rows: list[dict[str, Any]] = []
    for item_id, minimum, maximum in zip(test_ids, low, high, strict=True):
        image = root / test_root / f"{item_id}.png"
        if not image.is_file():
            raise FileNotFoundError(f"missing test image for queue: {image}")
        rows.append(
            {
                "item_id": item_id,
                "status": "reviewed" if item_id in test_reviewed else "unreviewed",
                "image_path": str(Path(test_root) / f"{item_id}.png"),
                "source_probability_min": float(minimum),
                "source_probability_max": float(maximum),
            }
        )
    return rows


def _json_bytes(payload: Any) -> bytes:
    return (json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def _csv_bytes(fieldnames: list[str], rows: list[dict[str, Any]]) -> bytes:
    from io import StringIO

    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="raise")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def _write_new_files(run_dir: Path, files: dict[str, bytes]) -> None:
    existing = [name for name in files if (run_dir / name).exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite aggregate outputs: {existing}")
    temporary: list[tuple[Path, Path]] = []
    try:
        for name, content in files.items():
            target = run_dir / name
            descriptor, temporary_name = tempfile.mkstemp(prefix=f".{name}.", dir=run_dir)
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            temporary.append((Path(temporary_name), target))
        for source, target in temporary:
            os.replace(source, target)
    except BaseException:
        for source, _ in temporary:
            source.unlink(missing_ok=True)
        raise


def aggregate(run_dir: Path) -> dict[str, Any]:
    run_dir = run_dir.resolve()
    root = run_dir.parents[3]
    config_path = run_dir / "config.json"
    config = _read_json(config_path)
    if not isinstance(config, dict) or config.get("output") != str(run_dir.relative_to(root)):
        raise ValueError(f"{config_path}: output path does not pin this run directory")
    for required in ("prediction_source", "test_ids", "test_root", "input_sha256"):
        if required not in config:
            raise ValueError(f"{config_path}: missing {required}")
    for relative, expected in config["input_sha256"].items():
        if not isinstance(relative, str) or not isinstance(expected, str) or _sha256(root / relative) != expected:
            raise ValueError(f"config input drift: {relative}")

    missing = [str(run_dir / f"annotations_{reviewer}.json") for reviewer in REVIEWERS
               if not (run_dir / f"annotations_{reviewer}.json").is_file()]
    if missing:
        raise FileNotFoundError("final annotations are required before aggregation: " + ", ".join(missing))

    mapping = _load_mapping(run_dir)
    assignments = {reviewer: _load_assignment(root, run_dir, reviewer) for reviewer in REVIEWERS}
    _check_assignment_topology(mapping, assignments)
    by_reviewer = {
        reviewer: _normalise_annotation(root, run_dir / f"annotations_{reviewer}.json", reviewer, assignments[reviewer])
        for reviewer in REVIEWERS
    }
    source_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rows in by_reviewer.values():
        for review_id, row in rows.items():
            source_rows[review_id].append(row)
    if set(source_rows) != set(mapping) or any(len(rows) not in {1, 2} for rows in source_rows.values()):
        raise ValueError("annotation source rows do not match the validated assignment topology")
    consensus = {review_id: _consensus(rows) for review_id, rows in source_rows.items()}

    test_records: list[dict[str, Any]] = []
    for review_id, mapping_row in sorted(mapping.items()):
        if mapping_row["split"] != "test":
            continue
        result = consensus[review_id]
        test_records.append(
            {
                "item_id": mapping_row["item_id"],
                "labels": result["labels"],
                "quality": result["quality"],
                "confidence": result["confidence"],
                "notes": result["notes"],
                "reviewer_ids": result["reviewer_ids"],
                "evidence_pages": result["evidence_pages"],
            }
        )
    if len(test_records) != 340 or len({record["item_id"] for record in test_records}) != 340:
        raise ValueError("aggregation did not yield exactly 340 unique selected test items")

    annotation_json = {
        "kind": "blinded_visual_annotation_consensus",
        "test_annotations": test_records,
        "quality_rule": "0 if any of ten defects is 1; 1 if all ten are 0; null otherwise",
    }
    csv_rows: list[dict[str, Any]] = []
    for record in test_records:
        row: dict[str, Any] = {"item_id": record["item_id"]}
        row.update({label: "" if record["labels"][label] is None else record["labels"][label] for label in LABELS})
        row[QUALITY] = "" if record["quality"] is None else record["quality"]
        row["confidence"] = json.dumps(record["confidence"], sort_keys=True)
        row["notes"] = json.dumps(record["notes"], ensure_ascii=False)
        row["reviewer_ids"] = ";".join(record["reviewer_ids"])
        row["evidence_pages"] = ";".join(record["evidence_pages"])
        csv_rows.append(row)

    queue = _queue_rows(root, config, {record["item_id"] for record in test_records})
    control_results = _control_metrics(mapping, consensus)
    duplicate_agreement = _duplicate_agreement(source_rows)
    summary = {
        "kind": "blinded_visual_annotation_aggregation",
        "test_rows": len(test_records),
        "control_rows": 24,
        "reviewer_assignment_rows": {reviewer: len(assignments[reviewer]["ids"]) for reviewer in REVIEWERS},
        "duplicate_test_review_ids": duplicate_agreement["duplicates"],
        "queue_rows": len(queue),
        "queue_reviewed": sum(row["status"] == "reviewed" for row in queue),
        "queue_unreviewed": sum(row["status"] == "unreviewed" for row in queue),
        "outputs": list(OUTPUT_NAMES),
        "test_metrics": "not computed; hidden test labels are unavailable",
        "source_annotation_files": [f"annotations_{reviewer}.json" for reviewer in REVIEWERS],
    }

    files = {
        "ai_visual_annotations.json": _json_bytes(annotation_json),
        "ai_visual_annotations.csv": _csv_bytes(
            ["item_id", *LABELS, QUALITY, "confidence", "notes", "reviewer_ids", "evidence_pages"], csv_rows
        ),
        "control_results.json": _json_bytes(control_results),
        "duplicate_agreement.json": _json_bytes(duplicate_agreement),
        "summary.json": _json_bytes(summary),
        "queue_all669.csv": _csv_bytes(
            ["item_id", "status", "image_path", "source_probability_min", "source_probability_max"], queue
        ),
    }
    _write_new_files(run_dir, files)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path(__file__).resolve().parent)
    arguments = parser.parse_args()
    print(json.dumps(aggregate(arguments.run_dir), ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
