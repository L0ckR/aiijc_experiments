#!/usr/bin/env python3
"""Build a local, read-only gallery from completed blinded-annotation outputs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any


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
UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _strict_label(value: Any, context: str) -> int | None:
    if value is None:
        return None
    if type(value) is int and value in (0, 1):
        return value
    raise ValueError(f"{context}: expected exact 0, 1, or null")


def _relative_image(run_dir: Path, root: Path, source_path: Any, item_id: str) -> str:
    expected = Path("data") / "AIC_data" / "test" / f"{item_id}.png"
    if source_path != str(expected):
        raise ValueError(f"queue image path for {item_id} is not canonical test PNG")
    image = root / expected
    if not image.is_file():
        raise FileNotFoundError(f"gallery source image missing: {image}")
    return os.path.relpath(image, run_dir).replace(os.sep, "/")


def _annotation_map(path: Path) -> dict[str, dict[str, Any]]:
    payload = _read_json(path)
    if not isinstance(payload, dict) or set(payload) != {"kind", "test_annotations", "quality_rule"}:
        raise ValueError(f"{path}: unexpected aggregate JSON schema")
    records = payload["test_annotations"]
    if not isinstance(records, list) or len(records) != 340:
        raise ValueError(f"{path}: expected 340 test annotation records")
    result: dict[str, dict[str, Any]] = {}
    for index, record in enumerate(records):
        context = f"{path}: record {index}"
        if not isinstance(record, dict) or set(record) != {
            "item_id", "labels", "quality", "confidence", "notes", "reviewer_ids", "evidence_pages"
        }:
            raise ValueError(f"{context}: unexpected record schema")
        item_id = record["item_id"]
        if not isinstance(item_id, str) or not UUID_RE.fullmatch(item_id) or item_id in result:
            raise ValueError(f"{context}: invalid or duplicate item_id")
        labels = record["labels"]
        if not isinstance(labels, dict) or set(labels) != set(LABELS):
            raise ValueError(f"{context}: invalid labels")
        checked_labels = {label: _strict_label(labels[label], f"{context}: {label}") for label in LABELS}
        quality = _strict_label(record["quality"], f"{context}: quality")
        derived = 0 if any(value == 1 for value in checked_labels.values()) else (
            1 if all(value == 0 for value in checked_labels.values()) else None
        )
        if quality != derived:
            raise ValueError(f"{context}: quality disagrees with strict defect-derived value")
        if not isinstance(record["confidence"], dict):
            raise ValueError(f"{context}: confidence must preserve per-reviewer values")
        if not isinstance(record["notes"], list) or not isinstance(record["reviewer_ids"], list):
            raise ValueError(f"{context}: notes/reviewer_ids schema drift")
        if not isinstance(record["evidence_pages"], list):
            raise ValueError(f"{context}: evidence_pages schema drift")
        result[item_id] = {
            "labels": checked_labels,
            "quality": quality,
            "confidence": record["confidence"],
            "notes": record["notes"],
            "reviewer_ids": record["reviewer_ids"],
            "evidence_pages": record["evidence_pages"],
        }
    return result


def _queue_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        expected = ["item_id", "status", "image_path", "source_probability_min", "source_probability_max"]
        if reader.fieldnames != expected:
            raise ValueError(f"{path}: unexpected queue CSV header")
        rows = list(reader)
    if len(rows) != 669:
        raise ValueError(f"{path}: expected exactly 669 test objects")
    identifiers = [row["item_id"] for row in rows]
    if len(set(identifiers)) != 669 or any(not UUID_RE.fullmatch(item_id) for item_id in identifiers):
        raise ValueError(f"{path}: invalid or duplicate item_id")
    for index, row in enumerate(rows):
        if set(row) != set(expected) or row["status"] not in {"reviewed", "unreviewed"}:
            raise ValueError(f"{path}: invalid queue row {index}")
        try:
            minimum = float(row["source_probability_min"])
            maximum = float(row["source_probability_max"])
        except ValueError as exc:
            raise ValueError(f"{path}: non-numeric source range at row {index}") from exc
        if not (math.isfinite(minimum) and math.isfinite(maximum) and minimum <= maximum):
            raise ValueError(f"{path}: invalid source range at row {index}")
    return rows


def _gallery_records(run_dir: Path, root: Path) -> tuple[list[dict[str, Any]], dict[str, str]]:
    annotation_path = run_dir / "ai_visual_annotations.json"
    queue_path = run_dir / "queue_all669.csv"
    missing = [str(path) for path in (annotation_path, queue_path) if not path.is_file()]
    if missing:
        raise FileNotFoundError("completed aggregate outputs are required before building REVIEW.html: " + ", ".join(missing))
    annotations = _annotation_map(annotation_path)
    queue = _queue_rows(queue_path)
    reviewed = {row["item_id"] for row in queue if row["status"] == "reviewed"}
    if reviewed != set(annotations):
        raise ValueError("queue reviewed IDs do not exactly match aggregated annotation IDs")
    if len(reviewed) != 340:
        raise ValueError("queue must mark exactly 340 objects reviewed")
    records: list[dict[str, Any]] = []
    for row in queue:
        item_id = row["item_id"]
        minimum = float(row["source_probability_min"])
        maximum = float(row["source_probability_max"])
        annotation = annotations.get(item_id)
        records.append(
            {
                "item_id": item_id,
                "status": row["status"],
                "image_path": _relative_image(run_dir, root, row["image_path"], item_id),
                "source_probability_min": minimum,
                "source_probability_max": maximum,
                # A range-only display flag. It is not a label or an evaluation claim.
                "model_disagreement": minimum < 0.2 and maximum > 0.8,
                "annotation": annotation,
            }
        )
    return records, {
        "ai_visual_annotations.json": _sha256(annotation_path),
        "queue_all669.csv": _sha256(queue_path),
    }


def _page() -> str:
    """Static shell; dynamic values are inserted by JavaScript through textContent."""
    return """<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AI визуальная гипотеза — ручной просмотр</title>
<style>
:root { color-scheme: light dark; font-family: system-ui, sans-serif; }
body { margin: 0; background: Canvas; color: CanvasText; }
header { position: sticky; top: 0; z-index: 2; padding: 1rem; background: Canvas; border-bottom: 1px solid color-mix(in srgb, CanvasText 25%, transparent); }
h1 { margin: 0 0 .35rem; font-size: 1.25rem; } .warning { margin: 0; max-width: 75rem; }
.controls { display: flex; gap: .65rem; flex-wrap: wrap; align-items: center; margin-top: .85rem; }
input, select, button { font: inherit; padding: .35rem .5rem; }
#count { margin-left: auto; font-variant-numeric: tabular-nums; }
main { padding: 1rem; max-width: 1500px; margin: auto; }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(310px, 1fr)); gap: 1rem; }
.card { border: 1px solid color-mix(in srgb, CanvasText 27%, transparent); border-radius: .5rem; overflow: hidden; }
.card a { display: block; background: #111; } .card img { display: block; width: 100%; height: auto; }
.content { padding: .75rem; } .topline { display:flex; justify-content:space-between; gap:.5rem; overflow-wrap:anywhere; }
.pill { border: 1px solid currentColor; border-radius: 999px; padding: .08rem .45rem; white-space: nowrap; }
.labels { display: flex; flex-wrap: wrap; gap: .3rem; margin-top: .6rem; }
.label { padding: .12rem .35rem; border-radius: .3rem; background: color-mix(in srgb, CanvasText 10%, transparent); }
.label.one { background: #9d2828; color: white; } .label.unknown { opacity: .65; }
details { margin-top: .6rem; } pre { white-space: pre-wrap; overflow-wrap: anywhere; margin: .35rem 0 0; font: inherit; }
.pager { display: flex; justify-content:center; align-items:center; gap:.8rem; padding: 1.2rem; }
.muted { opacity:.72; } .empty { padding: 2rem; text-align:center; }
</style>
</head>
<body>
<header>
  <h1>AI визуальная гипотеза</h1>
  <p class="warning">Локальный read-only просмотр шести исходных ракурсов. Это не score, не ground truth и не автоматическая submission.</p>
  <div class="controls">
    <label>Фильтр <select id="filter"><option value="all">all</option><option value="reviewed">reviewed</option><option value="uncertain_quality">uncertain_quality</option><option value="model_disagreement">model_disagreement</option></select></label>
    <label>UUID <input id="search" type="search" autocomplete="off" placeholder="часть UUID"></label>
    <span id="count"></span>
  </div>
</header>
<main><div id="grid" class="grid"></div><div id="pager" class="pager"></div></main>
<script id="gallery-data" type="application/json">__DATA__</script>
<script>
"use strict";
const DATA = JSON.parse(document.getElementById("gallery-data").textContent);
const PER_PAGE = 12;
let page = 0;
const filter = document.getElementById("filter"), search = document.getElementById("search");
const grid = document.getElementById("grid"), pager = document.getElementById("pager"), count = document.getElementById("count");
function text(parent, value) { parent.textContent = value == null ? "" : String(value); return parent; }
function node(tag, className) { const x = document.createElement(tag); if (className) x.className = className; return x; }
function showValue(value) { return value === null ? "null" : String(value); }
function filtered() {
  const needle = search.value.trim().toLowerCase();
  return DATA.records.filter(r => {
    const selected = filter.value === "all" || (filter.value === "reviewed" && r.status === "reviewed") ||
      (filter.value === "uncertain_quality" && r.annotation && r.annotation.quality === null) ||
      (filter.value === "model_disagreement" && r.model_disagreement);
    return selected && (!needle || r.item_id.includes(needle));
  });
}
function card(record) {
  const article = node("article", "card");
  const anchor = node("a"); anchor.href = record.image_path; anchor.target = "_blank"; anchor.rel = "noopener";
  const image = node("img"); image.src = record.image_path; image.loading = "lazy"; image.alt = "Six source views for " + record.item_id;
  anchor.append(image); article.append(anchor);
  const content = node("div", "content"), topline = node("div", "topline");
  topline.append(text(node("code"), record.item_id)); topline.append(text(node("span", "pill"), record.status)); content.append(topline);
  const range = node("p", "muted"); text(range, "Saved source range: " + record.source_probability_min.toFixed(4) + " … " + record.source_probability_max.toFixed(4)); content.append(range);
  if (record.model_disagreement) content.append(text(node("p", "muted"), "model_disagreement: source-range flag"));
  if (record.annotation) {
    content.append(text(node("p"), "AI quality: " + showValue(record.annotation.quality)));
    const labels = node("div", "labels");
    Object.entries(record.annotation.labels).forEach(([name, value]) => {
      const label = node("span", "label" + (value === 1 ? " one" : value === null ? " unknown" : ""));
      text(label, name + ": " + showValue(value)); labels.append(label);
    });
    content.append(labels);
    const details = node("details"), summary = node("summary"); text(summary, "AI notes, confidence, evidence"); details.append(summary);
    const metadata = node("pre"); text(metadata, JSON.stringify({confidence: record.annotation.confidence, notes: record.annotation.notes, reviewer_ids: record.annotation.reviewer_ids, evidence_pages: record.annotation.evidence_pages}, null, 2)); details.append(metadata); content.append(details);
  } else {
    content.append(text(node("p", "muted"), "No AI visual annotation for this unreviewed object."));
  }
  article.append(content); return article;
}
function render() {
  const rows = filtered(), pages = Math.max(1, Math.ceil(rows.length / PER_PAGE));
  page = Math.min(page, pages - 1); grid.replaceChildren();
  if (!rows.length) grid.append(text(node("p", "empty"), "No objects match this filter."));
  rows.slice(page * PER_PAGE, (page + 1) * PER_PAGE).forEach(r => grid.append(card(r)));
  count.textContent = rows.length + " objects";
  pager.replaceChildren();
  const previous = node("button"); previous.type = "button"; previous.disabled = page === 0; text(previous, "Previous"); previous.onclick = () => { page--; render(); };
  const next = node("button"); next.type = "button"; next.disabled = page + 1 >= pages; text(next, "Next"); next.onclick = () => { page++; render(); };
  pager.append(previous, text(node("span"), "Page " + (page + 1) + " / " + pages), next);
}
filter.addEventListener("change", () => { page = 0; render(); });
search.addEventListener("input", () => { page = 0; render(); });
render();
</script>
</body></html>
"""


def build(run_dir: Path) -> Path:
    run_dir = run_dir.resolve()
    root = run_dir.parents[3]
    records, source_hashes = _gallery_records(run_dir, root)
    output = run_dir / "REVIEW.html"
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing gallery: {output}")
    data = {
        "kind": "ai_visual_hypothesis_read_only_gallery",
        "records": records,
        "meta": {
            "records": len(records),
            "reviewed": sum(record["status"] == "reviewed" for record in records),
            "unreviewed": sum(record["status"] == "unreviewed" for record in records),
            "source_sha256": source_hashes,
            "notice": "AI visual hypothesis only; no score, ground truth, or automatic submission.",
        },
    }
    # JSON in a script element needs this escape even though rendering uses textContent.
    escaped_json = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("</", "<\\/")
    document = _page().replace("__DATA__", escaped_json)
    descriptor, temporary_name = tempfile.mkstemp(prefix=".REVIEW.html.", dir=run_dir)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            handle.write(document)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, output)
    except BaseException:
        Path(temporary_name).unlink(missing_ok=True)
        raise
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path(__file__).resolve().parent)
    arguments = parser.parse_args()
    print(build(arguments.run_dir))


if __name__ == "__main__":
    main()
