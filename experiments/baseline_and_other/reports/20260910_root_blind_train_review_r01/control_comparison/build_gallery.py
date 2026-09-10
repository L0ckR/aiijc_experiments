#!/usr/bin/env python3
"""Build the read-only gallery for Root's fresh, now-unblinded train controls."""

from __future__ import annotations

import argparse
import hashlib
import html
import importlib.util
import json
import os
import tempfile
from collections import Counter
from pathlib import Path


HERE = Path(__file__).resolve().parent
OLD_VALIDATOR = (
    HERE.parents[1]
    / "20260910_blind_test_visual_annotation_r01"
    / "control_comparison"
    / "build_gallery.py"
)


def _load_validated_cases(cases_path: Path):
    """Validate fresh blind-copy paths, then reuse the agreed r03 value checks."""
    if not cases_path.is_file():
        raise FileNotFoundError(f"control comparison input is not ready: {cases_path}")
    if not OLD_VALIDATOR.is_file():
        raise FileNotFoundError(f"agreed schema validator is missing: {OLD_VALIDATOR}")
    specification = importlib.util.spec_from_file_location("prior_control_gallery_validator", OLD_VALIDATOR)
    if specification is None or specification.loader is None:
        raise ImportError("could not load the agreed control cases validator")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    cases_path = cases_path.resolve()
    comparison_dir = cases_path.parent
    run_dir = comparison_dir.parent
    root = run_dir.parents[3]
    payload = json.loads(cases_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or set(payload) != {"schema_version", "labels", "source_order", "cases"}:
        raise ValueError(f"{cases_path}: unexpected top-level schema")
    if tuple(payload["labels"]) != module.LABELS or not isinstance(payload["cases"], list) or len(payload["cases"]) != 24:
        raise ValueError(f"{cases_path}: expected the agreed 24-case canonical schema")
    sources = tuple(payload["source_order"])
    if len(sources) != 7 or len(set(sources)) != 7 or any(not isinstance(source, str) or not source for source in sources):
        raise ValueError(f"{cases_path}: expected seven unique source names")
    run_config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    asset_root = Path(run_config["asset_output"])

    def digest(path: Path) -> str:
        with path.open("rb") as handle:
            return hashlib.file_digest(handle, "sha256").hexdigest()

    rewritten = []
    for index, case in enumerate(payload["cases"]):
        if not isinstance(case, dict):
            raise ValueError(f"{cases_path}: case {index} is not an object")
        review_id, item_id = case.get("review_id"), case.get("item_id")
        expected_copy = asset_root / "full_images" / f"{review_id}.png"
        if case.get("image_path") != str(expected_copy):
            raise ValueError(f"{cases_path}: case {index} does not reference its frozen blind copy")
        copy_path = root / expected_copy
        source_path = root / "data" / "AIC_data" / "train" / f"{item_id}.png"
        if not copy_path.is_file() or not source_path.is_file() or digest(copy_path) != digest(source_path):
            raise ValueError(f"{cases_path}: case {index} blind copy does not exactly match original train PNG")
        rewritten_case = dict(case)
        rewritten_case["image_path"] = str(Path("data") / "AIC_data" / "train" / f"{item_id}.png")
        rewritten.append(module._validate_case(rewritten_case, index, sources, root, comparison_dir))
    if len({case["item_id"] for case in rewritten}) != 24 or len({case["review_id"] for case in rewritten}) != 24:
        raise ValueError(f"{cases_path}: item_id and review_id must each be unique")
    if Counter(case["control_group"] for case in rewritten) != Counter({"good": 12, "low": 12}):
        raise ValueError(f"{cases_path}: expected 12 good and 12 low controls")
    if {case["reviewer"] for case in rewritten} != {"root"}:
        raise ValueError(f"{cases_path}: expected one personal root reviewer")
    previous_rows = json.loads((root / run_config["exclude_mapping"]).read_text(encoding="utf-8"))
    previous_ids = {row["item_id"] for row in previous_rows if row.get("split") == "train"}
    if len(previous_ids) != 24 or previous_ids & {case["item_id"] for case in rewritten}:
        raise ValueError(f"{cases_path}: fresh controls overlap the previous 24 controls")
    return rewritten, sources, root, run_dir


def _value(value: int | None) -> str:
    return "?" if value is None else str(value)


def _error(prediction: int | None, truth: int) -> str:
    if prediction is None:
        return "unknown"
    if prediction == truth:
        return "agree"
    return "false positive" if prediction else "false negative"


def _rows(case: dict, sources: tuple[str, ...]) -> str:
    output = []
    for target, truth in case["original"].items():
        manual_error = _error(case["manual"][target], truth)
        stack_error = _error(case["stack_binary"][target], truth)
        classes = " ".join(
            piece for piece in (
                "manual-error" if manual_error.startswith("false") else "",
                "stack-error" if stack_error.startswith("false") else "",
                "manual-unknown" if manual_error == "unknown" else "",
            ) if piece
        )
        source_votes = " ".join(
            f"{html.escape(source)}:{case['source_votes'][source][target]}" for source in sources
        )
        output.append(
            f"<tr class=\"{classes}\"><th>{html.escape(target)}</th><td>{truth}</td>"
            f"<td>{_value(case['manual'][target])}</td><td>{html.escape(manual_error)}</td>"
            f"<td>{case['stack_binary'][target]}</td><td>{case['stack_probability'][target]:.4f}</td>"
            f"<td>{html.escape(stack_error)}</td><td>{case['positive_votes'][target]}/7</td>"
            f"<td class=\"votes\">{source_votes}</td></tr>"
        )
    return "\n".join(output)


def _card(case: dict, sources: tuple[str, ...]) -> str:
    manual_error = any(_error(case["manual"][target], truth).startswith("false") for target, truth in case["original"].items())
    stack_error = any(_error(case["stack_binary"][target], truth).startswith("false") for target, truth in case["original"].items())
    classes = " ".join(piece for piece in ("card", "manual-card-error" if manual_error else "", "stack-card-error" if stack_error else "") if piece)
    image = html.escape(case["image_path"], quote=True)
    return f"""<article class=\"{classes}\" data-manual=\"{str(manual_error).lower()}\" data-stack=\"{str(stack_error).lower()}\">
<h2>{html.escape(case['review_id'])} · {html.escape(case['control_group'])}</h2>
<p>Personal reviewer: {html.escape(case['reviewer'])} · outer OOF fold {case['outer_fold']} · <code>{html.escape(case['item_id'])}</code></p>
<p class=\"muted\">Selection: {html.escape(case['selection_reason'])}</p>
<a href=\"{image}\" target=\"_blank\" rel=\"noopener\"><img src=\"{image}\" loading=\"lazy\" alt=\"Six source views for control\"></a>
<div class=\"table-wrap\"><table><thead><tr><th>target</th><th>stored train</th><th>frozen root manual</th><th>manual diagnostic</th><th>Stack7 OOF</th><th>Stack7 probability</th><th>Stack7 diagnostic</th><th>positive votes</th><th>seven source votes</th></tr></thead><tbody>
{_rows(case, sources)}</tbody></table></div></article>"""


def _document(cases: list[dict], sources: tuple[str, ...]) -> str:
    cards = "\n".join(_card(case, sources) for case in cases)
    return f"""<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">
<title>Personal Root fresh24 train-control comparison</title><style>
body{{font-family:system-ui,sans-serif;margin:0;background:#fafafa;color:#202124}}header{{position:sticky;top:0;z-index:2;background:white;padding:1rem;border-bottom:1px solid #bbb}}h1{{margin:0}}p{{margin:.35rem 0}}.notice{{max-width:1100px}}main{{max-width:1450px;margin:auto;padding:1rem}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(580px,1fr));gap:1rem}}.card{{background:white;border:1px solid #bbb;border-radius:.45rem;padding:.75rem;overflow:hidden}}.card h2{{margin:0;font-size:1.05rem}}img{{display:block;width:100%;height:auto;margin:.65rem 0;background:#111}}.table-wrap{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;font-size:.78rem}}th,td{{border:1px solid #ccc;padding:.28rem;text-align:left;vertical-align:top}}th{{background:#f1f1f1}}tr.manual-error td{{background:#ffe0d6}}tr.stack-error td{{box-shadow:inset 0 0 0 9999px #fff6bf}}tr.manual-unknown td{{background:#ececec}}.votes{{white-space:nowrap;font-family:ui-monospace,monospace;font-size:.72rem}}.muted{{color:#555}}.hidden{{display:none}}select{{font:inherit;padding:.3rem}}@media(max-width:650px){{.grid{{grid-template-columns:1fr}}}}
</style></head><body><header><h1>Personal Root fresh24 train-control comparison</h1>
<p class=\"notice\">These are 24 known train controls personally reviewed by Root after a blind packet was frozen and unblinded: 12 good and 12 low, sampled uniformly within stored quality after excluding the prior 24 controls. The reviewer had learned from the earlier controls, so this is a fresh diagnostic rather than a pristine baseline. It is distinct from the official hidden 669-row test set.</p>
<p>One frozen Root review is compared with stored train labels, Stack7 OOF outputs, and seven source votes. Red marks manual false positives/negatives; yellow marks Stack7 OOF false positives/negatives; gray marks manual uncertainty. This is diagnostic only: no score, automatic label override, or submission claim.</p>
<label>Error filter <select id=\"filter\"><option value=\"all\">all 24 controls</option><option value=\"manual\">Root manual errors</option><option value=\"stack\">Stack7 OOF errors</option><option value=\"either\">manual or Stack7 errors</option></select></label> <span id=\"count\"></span></header><main><div id=\"cards\" class=\"grid\">{cards}</div></main>
<script>const f=document.getElementById('filter'),c=[...document.querySelectorAll('.card')],n=document.getElementById('count');function u(){{let k=0;for(const x of c){{const m=x.dataset.manual==='true',s=x.dataset.stack==='true',v=f.value==='all'||f.value==='manual'&&m||f.value==='stack'&&s||f.value==='either'&&(m||s);x.classList.toggle('hidden',!v);if(v)k++;}}n.textContent=k+' controls shown';}}f.addEventListener('change',u);u();</script></body></html>"""


def build(cases_path: Path) -> Path:
    cases, sources, _root, _run = _load_validated_cases(cases_path)
    output = cases_path.resolve().parent / "CONTROL_REVIEW.html"
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing control gallery: {output}")
    descriptor, temporary = tempfile.mkstemp(prefix=".CONTROL_REVIEW.html.", dir=output.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            handle.write(_document(cases, sources))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, output)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=HERE / "cases.json")
    args = parser.parse_args()
    print(build(args.cases))


if __name__ == "__main__":
    main()
