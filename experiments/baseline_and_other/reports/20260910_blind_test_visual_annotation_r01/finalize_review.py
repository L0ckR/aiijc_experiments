"""Publish review data with per-target disagreement, preserving executed v1 outputs."""
import csv
import hashlib
import importlib.util
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[3]
LABELS = 'abstract artifacts intersection lowpoly noisy open partial scale set simple'.split()
TARGETS = LABELS + ['quality']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(name, value):
    p = RUN / name
    if p.exists():
        raise FileExistsError(p)
    p.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def write_csv(name, rows, fields):
    with (RUN / name).open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    cfg = json.loads((RUN / 'config.json').read_text())
    frozen = json.loads((RUN / 'PRE_UNBLIND_FREEZE.json').read_text())
    for p, h in frozen['hashes'].items():
        assert sha(RUN / p) == h, p
    for p, h in cfg['input_sha256'].items():
        assert sha(ROOT / p) == h, p
    data = json.loads((RUN / 'ai_visual_annotations.json').read_text())['test_annotations']
    by_id = {x['item_id']: x for x in data}
    with np.load(ROOT / cfg['prediction_source'], allow_pickle=False) as z:
        ids = z['item_id'].tolist()
        sources = [k for k in z.files if k != 'item_id']
        x = np.stack([z[k] for k in sources])
    assert x.shape == (7, 669, 11) and np.isfinite(x).all() and (x >= 0).all() and (x <= 1).all()
    lo, hi = x.min(0), x.max(0)
    conflict = (lo < .2) & (hi > .8)
    queue, records, plain = [], [], []
    for i, item in enumerate(ids):
        a = by_id.get(item)
        names = [TARGETS[j] for j in np.flatnonzero(conflict[i])]
        widest = int(np.argmax(hi[i] - lo[i]))
        image_path = ROOT / 'data/AIC_data/test' / f'{item}.png'
        assert image_path.is_file()
        row = {'item_id': item, 'status': 'reviewed' if a else 'unreviewed',
               'strong_disagreement': int(bool(names)), 'disagreement_targets': ';'.join(names),
               'widest_target': TARGETS[widest], 'source_probability_min': float(lo[i, widest]),
               'source_probability_max': float(hi[i, widest]),
               'image_path': str(image_path.relative_to(ROOT))}
        queue.append(row)
        records.append({**row, 'model_disagreement': bool(names), 'annotation': a,
                        'image_path': os.path.relpath(image_path, RUN),
                        'source_probabilities': {TARGETS[j]: {s: float(x[k, i, j]) for k, s in enumerate(sources)} for j in range(11)}})
        if a:
            plain.append({'item_id': item, **{k: a['labels'][k] for k in LABELS}, 'quality': a['quality']})
    assert sum(r['strong_disagreement'] for r in queue) == 340
    assert {r['item_id'] for r in queue if r['strong_disagreement']} == set(by_id)
    assert len(plain) == 340
    write_csv('review_queue_v2.csv', queue, list(queue[0]))
    write_csv('labels_340.csv', plain, ['item_id', *TARGETS])
    with (ROOT / cfg['selection']['add_previous_changed_ids']).open() as f:
        changed = [r['item_id'] for r in csv.DictReader(f)]
    changed_annotations = [{**by_id[item], 'previous_submission_quality': 0, 'kd43_submission_quality': 1} for item in changed]
    dump('six_changed_visual_review.json', {'role': 'Visual hypotheses only; neither per-ID hidden labels nor identification from aggregate LB.', 'objects': changed_annotations})
    stats = {'execution_status': 'completed', 'test_rows': 669, 'visually_reviewed_test': 340,
             'not_visually_reviewed_test': 329, 'control_rows': 24, 'primary_review_assignments': 376,
             'contact_pages_viewed': 95, 'full_sheets_viewed': 16,
             'quality_counts': dict(Counter('unknown' if r['quality'] is None else str(r['quality']) for r in data)),
             'per_defect_annotation_counts': {k: dict(Counter('unknown' if r['labels'][k] is None else str(r['labels'][k]) for r in data)) for k in LABELS},
             'strong_model_disagreement_by_target': {k: int(conflict[:, j].sum()) for j, k in enumerate(TARGETS)},
             'six_changed_visual_quality_counts': dict(Counter(str(r['quality']) for r in changed_annotations)),
             'control_diagnostics_source': 'control_results.json', 'duplicate_diagnostics_source': 'duplicate_agreement.json',
             'decision': 'Do not use these AI labels as official truth, automatic submission overrides, or new supervised training labels. Controls reveal excessive open/simple positives and missed good objects.',
             'new_submission': None, 'test_score': None,
             'historical_display_bug': 'REVIEW.html used cross-target extrema for a disagreement flag. The selected IDs and labels were correct. REVIEW_V2.html/review_queue_v2.csv use same-target extrema; v1 retained for provenance.',
             'sources_sha256': {p: sha(RUN / p) for p in ['ai_visual_annotations.json', 'control_results.json', 'PRE_UNBLIND_FREEZE.json', 'aggregate.py', 'build_gallery.py']},
             'finalizer_sha256': sha(__file__)}
    dump('visual_review_results.json', stats)
    spec = importlib.util.spec_from_file_location('visual_gallery_template', RUN / 'build_gallery.py')
    template = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(template)
    html = template._page()
    replacements = {
        'Локальный read-only просмотр шести исходных ракурсов. Это не score, не ground truth и не автоматическая submission.':
            'Просмотрены 340 спорных объектов из 669. Метки — AI-гипотезы; «?» означает неопределённость. Контроль выявил лишние open/simple: автоматическая замена ответов не обоснована.',
        '<option value="all">all</option>': '<option value="all">Все 669</option>',
        '<option value="reviewed">reviewed</option>': '<option value="reviewed" selected>Просмотренные 340</option>',
        '<option value="uncertain_quality">uncertain_quality</option>': '<option value="uncertain_quality">Неопределённый quality</option>',
        '<option value="model_disagreement">model_disagreement</option>': '<option value="model_disagreement">Сильные расхождения моделей</option>',
        'return value === null ? "null" : String(value);': 'return value === null ? "?" : String(value);',
        '"Saved source range: " + record.source_probability_min.toFixed(4)': '"Вероятности семи моделей, метка " + record.widest_target + ": " + record.source_probability_min.toFixed(4)',
        '"model_disagreement: source-range flag"': '"Расхождения по меткам: " + record.disagreement_targets',
        '"AI quality: "': '"AI quality (1 — good, 0 — low): "',
        '"AI notes, confidence, evidence"': '"Обоснование, уверенность и просмотренные изображения"',
        '"No AI visual annotation for this unreviewed object."': '"Этот объект ещё не просмотрен. AI-разметки нет."',
        '"No objects match this filter."': '"По этому фильтру объектов нет."',
        '" objects"': '" объектов"', '"Previous"': '"Назад"', '"Next"': '"Вперёд"', '"Page "': '"Страница "',
    }
    for old, new in replacements.items():
        assert old in html, old
        html = html.replace(old, new)
    payload = {'kind': 'ai_visual_review_v2', 'records': records, 'meta': stats}
    html = html.replace('__DATA__', json.dumps(payload, ensure_ascii=False, allow_nan=False).replace('</', '<\\/'))
    (RUN / 'REVIEW_V2.html').write_text(html)
    print(json.dumps({k: stats[k] for k in ['visually_reviewed_test', 'quality_counts', 'six_changed_visual_quality_counts']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
