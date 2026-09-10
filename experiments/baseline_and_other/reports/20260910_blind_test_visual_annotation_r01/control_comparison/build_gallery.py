#!/usr/bin/env python3
"""Build a local control-comparison gallery from Sol's validated cases.json.

The input contains only the 24 known train controls.  It must never be used to
present claims about the 669-row hidden official test set.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any


LABELS = (
    "abstract", "artifacts", "intersection", "lowpoly", "noisy", "open",
    "partial", "scale", "set", "simple", "quality",
)


def _binary(value: Any, context: str) -> int:
    if type(value) is int and value in (0, 1):
        return value
    raise ValueError(f"{context}: expected exact integer 0 or 1")


def _nullable_binary(value: Any, context: str) -> int | None:
    if value is None:
        return None
    return _binary(value, context)


def _vote_count(value: Any, context: str, total_sources: int) -> int:
    if type(value) is int and 0 <= value <= total_sources:
        return value
    raise ValueError(f"{context}: expected exact integer from 0 through {total_sources}")


def _probability(value: Any, context: str) -> float:
    if type(value) not in (int, float) or isinstance(value, bool):
        raise ValueError(f"{context}: expected a finite numeric probability")
    converted = float(value)
    if not math.isfinite(converted) or not 0.0 <= converted <= 1.0:
        raise ValueError(f"{context}: probability must be in [0, 1]")
    return converted


def _exact_mapping(value: Any, expected: tuple[str, ...], context: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != set(expected):
        raise ValueError(f"{context}: keys must exactly equal canonical labels")
    return value


def _error(prediction: int | None, truth: int) -> str:
    if prediction is None:
        return "unknown"
    if prediction == truth:
        return "agree"
    return "false_positive" if prediction == 1 else "false_negative"


def _bool_or_null(value: Any, expected: bool | None, context: str) -> None:
    if expected is None:
        if value is not None:
            raise ValueError(f"{context}: expected null")
    elif type(value) is not bool or value != expected:
        raise ValueError(f"{context}: expected {expected!r}")


def _validate_case(case: Any, index: int, source_order: tuple[str, ...], root: Path, comparison_dir: Path) -> dict[str, Any]:
    context = f"cases[{index}]"
    required = {
        "review_id", "item_id", "reviewer", "control_group", "selection_reason", "image_path", "outer_fold",
        "original_labels", "manual_labels", "manual_unknown_targets", "stack7_oof_binary", "stack7_oof_probability",
        "source_votes", "source_raw_probability", "expert_positive_votes", "per_target",
    }
    if not isinstance(case, dict) or set(case) != required:
        raise ValueError(f"{context}: unexpected schema")
    for field in ("review_id", "item_id", "reviewer", "selection_reason"):
        if not isinstance(case[field], str) or not case[field]:
            raise ValueError(f"{context}.{field}: expected non-empty string")
    if case["control_group"] not in {"good", "low"}:
        raise ValueError(f"{context}.control_group: expected good or low")
    if type(case["outer_fold"]) is not int or case["outer_fold"] < 0:
        raise ValueError(f"{context}.outer_fold: expected non-negative integer")
    expected_image = Path("data") / "AIC_data" / "train" / f"{case['item_id']}.png"
    if case["image_path"] != str(expected_image):
        raise ValueError(f"{context}.image_path: must be canonical train PNG path")
    image_path = root / expected_image
    if not image_path.is_file():
        raise FileNotFoundError(f"{context}: missing source image {image_path}")

    original = _exact_mapping(case["original_labels"], LABELS, f"{context}.original_labels")
    manual = _exact_mapping(case["manual_labels"], LABELS, f"{context}.manual_labels")
    stack_binary = _exact_mapping(case["stack7_oof_binary"], LABELS, f"{context}.stack7_oof_binary")
    stack_probability = _exact_mapping(case["stack7_oof_probability"], LABELS, f"{context}.stack7_oof_probability")
    positive_votes = _exact_mapping(case["expert_positive_votes"], LABELS, f"{context}.expert_positive_votes")
    original = {label: _binary(original[label], f"{context}.original_labels.{label}") for label in LABELS}
    manual = {label: _nullable_binary(manual[label], f"{context}.manual_labels.{label}") for label in LABELS}
    stack_binary = {label: _binary(stack_binary[label], f"{context}.stack7_oof_binary.{label}") for label in LABELS}
    stack_probability = {label: _probability(stack_probability[label], f"{context}.stack7_oof_probability.{label}") for label in LABELS}
    unknown = case["manual_unknown_targets"]
    if not isinstance(unknown, list) or len(unknown) != len(set(unknown)) or not set(unknown) <= set(LABELS):
        raise ValueError(f"{context}.manual_unknown_targets: invalid target list")
    if set(unknown) != {label for label in LABELS if manual[label] is None}:
        raise ValueError(f"{context}.manual_unknown_targets: differs from manual null values")

    source_votes = case["source_votes"]
    source_raw = case["source_raw_probability"]
    if not isinstance(source_votes, dict) or tuple(source_votes) != source_order:
        raise ValueError(f"{context}.source_votes: exact source order differs")
    if not isinstance(source_raw, dict) or tuple(source_raw) != source_order:
        raise ValueError(f"{context}.source_raw_probability: exact source order differs")
    checked_votes: dict[str, dict[str, int]] = {}
    checked_raw: dict[str, dict[str, float]] = {}
    for source in source_order:
        votes = _exact_mapping(source_votes[source], LABELS, f"{context}.source_votes.{source}")
        raw = _exact_mapping(source_raw[source], LABELS, f"{context}.source_raw_probability.{source}")
        checked_votes[source] = {label: _binary(votes[label], f"{context}.source_votes.{source}.{label}") for label in LABELS}
        checked_raw[source] = {label: _probability(raw[label], f"{context}.source_raw_probability.{source}.{label}") for label in LABELS}
    checked_positive = {
        label: _vote_count(positive_votes[label], f"{context}.expert_positive_votes.{label}", len(source_order))
        for label in LABELS
    }
    for label in LABELS:
        expected_positive = sum(checked_votes[source][label] for source in source_order)
        if checked_positive[label] != expected_positive:
            raise ValueError(f"{context}.expert_positive_votes.{label}: expected {expected_positive}")

    per_target = case["per_target"]
    if not isinstance(per_target, dict) or set(per_target) != set(LABELS):
        raise ValueError(f"{context}.per_target: expected canonical target mapping")
    for label in LABELS:
        target = per_target[label]
        expected_target_keys = {
            "original", "manual", "manual_correct", "stack7_binary", "stack7_probability", "stack7_correct",
            "source_votes", "source_raw_probability", "source_errors", "category",
        }
        if not isinstance(target, dict) or set(target) != expected_target_keys:
            raise ValueError(f"{context}.per_target.{label}: unexpected schema")
        if not isinstance(target["category"], str) or not target["category"]:
            raise ValueError(f"{context}.per_target.{label}.category: expected non-empty string")
        if _binary(target["original"], f"{context}.per_target.{label}.original") != original[label]:
            raise ValueError(f"{context}.per_target.{label}.original: differs from original_labels")
        if _nullable_binary(target["manual"], f"{context}.per_target.{label}.manual") != manual[label]:
            raise ValueError(f"{context}.per_target.{label}.manual: differs from manual_labels")
        _bool_or_null(target["manual_correct"], None if manual[label] is None else manual[label] == original[label],
                      f"{context}.per_target.{label}.manual_correct")
        if _binary(target["stack7_binary"], f"{context}.per_target.{label}.stack7_binary") != stack_binary[label]:
            raise ValueError(f"{context}.per_target.{label}.stack7_binary: differs from stack7_oof_binary")
        if _probability(target["stack7_probability"], f"{context}.per_target.{label}.stack7_probability") != stack_probability[label]:
            raise ValueError(f"{context}.per_target.{label}.stack7_probability: differs from stack7_oof_probability")
        _bool_or_null(target["stack7_correct"], stack_binary[label] == original[label],
                      f"{context}.per_target.{label}.stack7_correct")
        target_votes = target["source_votes"]
        target_raw = target["source_raw_probability"]
        if not isinstance(target_votes, dict) or tuple(target_votes) != source_order:
            raise ValueError(f"{context}.per_target.{label}.source_votes: source order differs")
        if not isinstance(target_raw, dict) or tuple(target_raw) != source_order:
            raise ValueError(f"{context}.per_target.{label}.source_raw_probability: source order differs")
        for source in source_order:
            if _binary(target_votes[source], f"{context}.per_target.{label}.source_votes.{source}") != checked_votes[source][label]:
                raise ValueError(f"{context}.per_target.{label}.source_votes.{source}: differs from source_votes")
            if _probability(target_raw[source], f"{context}.per_target.{label}.source_raw_probability.{source}") != checked_raw[source][label]:
                raise ValueError(f"{context}.per_target.{label}.source_raw_probability.{source}: differs from source_raw_probability")
        if not isinstance(target["source_errors"], dict) or tuple(target["source_errors"]) != source_order:
            raise ValueError(f"{context}.per_target.{label}.source_errors: source order differs")
        for source in source_order:
            expected_error = int(checked_votes[source][label] != original[label])
            if _binary(target["source_errors"][source], f"{context}.per_target.{label}.source_errors.{source}") != expected_error:
                raise ValueError(f"{context}.per_target.{label}.source_errors.{source}: differs from source vote error")

    relative_image = os.path.relpath(image_path, comparison_dir).replace(os.sep, "/")
    manual_errors = {label: _error(manual[label], original[label]) for label in LABELS}
    stack_errors = {label: _error(stack_binary[label], original[label]) for label in LABELS}
    return {
        "review_id": case["review_id"],
        "item_id": case["item_id"],
        "reviewer": case["reviewer"],
        "control_group": case["control_group"],
        "selection_reason": case["selection_reason"],
        "outer_fold": case["outer_fold"],
        "image_path": relative_image,
        "original": original,
        "manual": manual,
        "stack_binary": stack_binary,
        "stack_probability": stack_probability,
        "positive_votes": checked_positive,
        "source_votes": checked_votes,
        "source_raw": checked_raw,
        "manual_errors": manual_errors,
        "stack_errors": stack_errors,
        "manual_has_error": any(value in {"false_positive", "false_negative"} for value in manual_errors.values()),
        "stack_has_error": any(value in {"false_positive", "false_negative"} for value in stack_errors.values()),
    }


def _load_cases(cases_path: Path) -> tuple[list[dict[str, Any]], tuple[str, ...], Path, Path]:
    payload = json.loads(cases_path.read_text(encoding="utf-8"))
    required = {"schema_version", "labels", "source_order", "cases"}
    if not isinstance(payload, dict) or set(payload) != required:
        raise ValueError(f"{cases_path}: unexpected top-level schema")
    if type(payload["schema_version"]) is not int or payload["schema_version"] < 1:
        raise ValueError(f"{cases_path}: invalid schema_version")
    if tuple(payload["labels"]) != LABELS:
        raise ValueError(f"{cases_path}: labels are not the canonical 11-target order")
    if not isinstance(payload["source_order"], list) or len(payload["source_order"]) != 7:
        raise ValueError(f"{cases_path}: expected seven ordered sources")
    source_order = tuple(payload["source_order"])
    if len(set(source_order)) != 7 or any(not isinstance(source, str) or not source for source in source_order):
        raise ValueError(f"{cases_path}: invalid source_order")
    cases = payload["cases"]
    if not isinstance(cases, list) or len(cases) != 24:
        raise ValueError(f"{cases_path}: expected exactly 24 train controls")
    comparison_dir = cases_path.parent.resolve()
    run_dir = comparison_dir.parent
    root = run_dir.parents[3]
    checked = [_validate_case(case, index, source_order, root, comparison_dir) for index, case in enumerate(cases)]
    if len({case["item_id"] for case in checked}) != 24 or len({case["review_id"] for case in checked}) != 24:
        raise ValueError(f"{cases_path}: item_id/review_id must each be unique")
    groups = Counter(case["control_group"] for case in checked)
    if groups != Counter({"good": 12, "low": 12}):
        raise ValueError(f"{cases_path}: expected 12 good and 12 low controls, got {dict(groups)}")
    return checked, source_order, root, run_dir


def _display(value: int | None) -> str:
    return "?" if value is None else str(value)


def _table(case: dict[str, Any], source_order: tuple[str, ...]) -> str:
    rows = []
    for label in LABELS:
        manual_error = case["manual_errors"][label]
        stack_error = case["stack_errors"][label]
        row_class = " ".join(
            value for value in (
                "manual-error" if manual_error.startswith("false") else "",
                "stack-error" if stack_error.startswith("false") else "",
                "manual-unknown" if manual_error == "unknown" else "",
            ) if value
        )
        votes = " ".join(f"{html.escape(source)}:{case['source_votes'][source][label]}" for source in source_order)
        rows.append(
            f"<tr class=\"{row_class}\"><th>{html.escape(label)}</th>"
            f"<td>{case['original'][label]}</td>"
            f"<td>{_display(case['manual'][label])}</td><td>{html.escape(manual_error)}</td>"
            f"<td>{case['stack_binary'][label]}</td><td>{case['stack_probability'][label]:.4f}</td>"
            f"<td>{html.escape(stack_error)}</td><td>{case['positive_votes'][label]}/7</td>"
            f"<td class=\"votes\">{votes}</td></tr>"
        )
    return "\n".join(rows)


def _card(case: dict[str, Any], source_order: tuple[str, ...]) -> str:
    classes = " ".join(
        ["card", "manual-error" if case["manual_has_error"] else "", "stack-error" if case["stack_has_error"] else ""]
    )
    image = html.escape(case["image_path"], quote=True)
    return f"""<article id=\"{html.escape(case['review_id'], quote=True)}\" class=\"{classes}\"
 data-manual-error=\"{str(case['manual_has_error']).lower()}\" data-stack-error=\"{str(case['stack_has_error']).lower()}\">
<h2>{html.escape(case['review_id'])} · {html.escape(case['control_group'])}</h2>
<p><code>{html.escape(case['item_id'])}</code> · reviewer {html.escape(case['reviewer'])} · outer {case['outer_fold']}</p>
<p class=\"muted\">Selection: {html.escape(case['selection_reason'])}</p>
<a href=\"{image}\" target=\"_blank\" rel=\"noopener\"><img src=\"{image}\" loading=\"lazy\" alt=\"Six source views for {html.escape(case['item_id'], quote=True)}\"></a>
<div class=\"table-wrap\"><table><thead><tr><th>target</th><th>original</th><th>manual</th><th>manual diagnostic</th><th>Stack7 OOF</th><th>Stack7 probability</th><th>Stack7 diagnostic</th><th>positive votes</th><th>7 source votes</th></tr></thead><tbody>
{_table(case, source_order)}
</tbody></table></div></article>"""


def _document(cases: list[dict[str, Any]], source_order: tuple[str, ...]) -> str:
    cards = "\n".join(_card(case, source_order) for case in cases)
    return f"""<!doctype html>
<html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">
<title>Known train control comparison</title>
<style>
body{{font-family:system-ui,sans-serif;margin:0;background:#fafafa;color:#202124}} header{{position:sticky;top:0;background:#fff;padding:1rem;border-bottom:1px solid #bbb;z-index:2}}h1{{margin:0}}p{{margin:.35rem 0}}.notice{{max-width:1000px}}.controls{{margin-top:.75rem}}select{{font:inherit;padding:.3rem}}main{{max-width:1450px;margin:auto;padding:1rem}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(580px,1fr));gap:1rem}}.card{{background:#fff;border:1px solid #bbb;border-radius:.45rem;padding:.75rem;overflow:hidden}}.card h2{{margin:0;font-size:1.05rem}}img{{display:block;width:100%;height:auto;margin:.65rem 0;background:#111}}.table-wrap{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;font-size:.78rem}}th,td{{border:1px solid #ccc;padding:.28rem;text-align:left;vertical-align:top}}th{{background:#f1f1f1}}tr.manual-error td{{background:#ffe0d6}}tr.stack-error td{{box-shadow:inset 0 0 0 9999px #fff6bf}}tr.manual-unknown td{{background:#ececec}}.votes{{white-space:nowrap;font-family:ui-monospace,monospace;font-size:.72rem}}.muted{{color:#555}}.hidden{{display:none}}@media(max-width:650px){{.grid{{grid-template-columns:1fr}}}}
</style></head><body><header><h1>Known train control comparison</h1>
<p class=\"notice\">These are 24 known train controls inspected blind: 12 good and 12 low diagnostic controls, with one frozen manual review each. They are distinct from the official 669-row hidden test set. This page is diagnostic only; it makes no score, ground-truth, or automatic-submission claim.</p>
<p>Columns compare original train labels, frozen nullable manual labels, Stack7 out-of-fold outputs, and seven source votes. Red marks manual false positives/negatives; yellow marks Stack7 OOF false positives/negatives; gray marks manual uncertainty.</p>
<div class=\"controls\"><label>Error filter <select id=\"filter\"><option value=\"all\">all 24 controls</option><option value=\"manual\">manual errors</option><option value=\"stack\">Stack7 OOF errors</option><option value=\"either\">manual or Stack7 errors</option></select></label> <span id=\"count\"></span></div>
</header><main><div id=\"cards\" class=\"grid\">{cards}</div></main>
<script>const filter=document.getElementById('filter'),cards=[...document.querySelectorAll('.card')],count=document.getElementById('count');function update(){{let shown=0;for(const card of cards){{const m=card.dataset.manualError==='true',s=card.dataset.stackError==='true';const keep=filter.value==='all'||filter.value==='manual'&&m||filter.value==='stack'&&s||filter.value==='either'&&(m||s);card.classList.toggle('hidden',!keep);if(keep)shown++;}}count.textContent=shown+' controls shown';}}filter.addEventListener('change',update);update();</script>
</body></html>"""


def build(cases_path: Path) -> Path:
    if not cases_path.is_file():
        raise FileNotFoundError(f"control comparison input is not ready: {cases_path}")
    cases, source_order, _root, _run_dir = _load_cases(cases_path.resolve())
    output = cases_path.resolve().parent / "CONTROL_REVIEW.html"
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing control gallery: {output}")
    document = _document(cases, source_order)
    descriptor, temporary_name = tempfile.mkstemp(prefix=".CONTROL_REVIEW.html.", dir=output.parent)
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
    parser.add_argument("--cases", type=Path, default=Path(__file__).resolve().parent / "cases.json")
    arguments = parser.parse_args()
    print(build(arguments.cases))


if __name__ == "__main__":
    main()
