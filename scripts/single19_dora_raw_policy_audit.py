"""CPU-only train fold2 normal-policy audit; no model or checkpoint imports."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '2'
import csv
import hashlib
import json
from pathlib import Path
import resource
import sys
import time
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.single19_dora_raw_policy import sample_raw_policy, POLICIES
from src.paths import build_file_index


def digest(*arrays):
    h = hashlib.sha256()
    for array in arrays:
        h.update(array.tobytes())
    return h.hexdigest()


def main():
    out = Path('reports/single19_dora_raw_policy')
    out.mkdir(exist_ok=True)
    rows = json.loads(Path('reports/single19_topology_feasibility/results.json').read_text())['records']
    pool = [r for r in rows if r.get('ok') and 0 < r.get('faces', 1e9) <= 100000]
    labels = {r['item_id']: r for r in csv.DictReader(open('data/AIC_data/train.csv'))}
    folds = {r['item_id']: int(r['fold']) for r in csv.DictReader(open('models/folds.csv'))}
    defects = ('open', 'intersection', 'noisy')
    ids = [r['item_id'] for r in pool if any(int(labels[r['item_id']]['OUTPUT:'+k]) for k in defects)]
    prior = json.loads(Path('reports/single19_dora_sampler/audit.json').read_text())['records']
    for r in prior + sorted(pool, key=lambda r: (-r['faces'], r['item_id'])):
        if len(ids) < 32 and r['item_id'] not in ids:
            ids.append(r['item_id'])
    assert len(ids) == 32 and all(folds[i] == 2 for i in ids)
    index = build_file_index('data/AIC_data/train', '.npz')
    begin = time.monotonic()
    records = []
    for item in ids:
        with np.load(index[item], allow_pickle=False) as z:
            v, f = z['vertices'], z['faces']
        before = digest(v, f)
        policy_results, clouds = {}, {}
        for policy in POLICIES:
            start = time.monotonic()
            a, b, stats = sample_raw_policy(v, f, item, normal_policy=policy)
            elapsed = time.monotonic()-start
            np.random.seed(918)
            np.random.random(319)
            x, y, repeated = sample_raw_policy(v, f, item, normal_policy=policy)
            assert np.array_equal(a, x) and np.array_equal(b, y) and stats == repeated
            assert before == digest(v, f)
            policy_results[policy] = dict(stats=stats, seconds_first_call=elapsed,
                seconds_two_calls=time.monotonic()-start,
                process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                deterministic=True, raw_arrays_unchanged=True, output_sha256=digest(a, b),
                shape_each=list(a.shape), finite=bool(np.isfinite(a).all() and np.isfinite(b).all()),
                max_unit_normal_error=float(max(np.abs(np.linalg.norm(c[:, 3:], axis=1)-1).max() for c in (a,b))))
            clouds[policy] = (a, b)
        comparison = {}
        for branch, left, right in zip(('coarse', 'sharp'), clouds['face'], clouds['area_weighted_vertex']):
            assert np.array_equal(left[:, :3], right[:, :3])
            angles = np.rad2deg(np.arccos(np.clip((left[:, 3:].astype(float)*right[:, 3:]).sum(1), -1, 1)))
            comparison[branch] = dict(xyz_identical=True, normal_angle_mean_deg=float(angles.mean()),
                normal_angle_p95_deg=float(np.percentile(angles,95)), fraction_over_15_deg=float(np.mean(angles>15)))
        records.append(dict(item_id=item, fold=folds[item], labels={k:int(labels[item]['OUTPUT:'+k]) for k in defects},
            source_sha256=hashlib.sha256(index[item].read_bytes()).hexdigest(), raw_arrays_sha256=before,
            policies=policy_results, comparison=comparison))
    result = dict(processed=len(records), selected_ids=ids, selection='All open/intersection/noisy positives from prior successful <=100000-face fold2 pool; then prior eight; then largest eligible by faces/id until 32. Labels used only for audit coverage.',
        candidate_pool_count=len(pool), count_per_branch=32768, seconds=time.monotonic()-begin,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
        no_remesh=True, no_weights=True, no_gpu=True, no_model_run=True, records=records,
        source_sha256={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ['src/single19_dora_raw_policy.py','scripts/single19_dora_raw_policy_audit.py','tests/test_single19_dora_raw_policy.py']})
    result['summary'] = {k:dict(objects=sum(r['labels'][k] for r in records),
        sharp_fallback_objects=sum(r['labels'][k] and r['policies']['face']['stats']['sharp_fallback_uniform'] for r in records),
        mean_coarse_normal_angle_deg=float(np.mean([r['comparison']['coarse']['normal_angle_mean_deg'] for r in records if r['labels'][k]]))) for k in defects}
    result['summary']['all'] = dict(sharp_fallback_objects=sum(r['policies']['face']['stats']['sharp_fallback_uniform'] for r in records),
        boundary_objects=sum(r['policies']['face']['stats']['boundary_edges']>0 for r in records),
        nonmanifold_objects=sum(r['policies']['face']['stats']['nonmanifold_edges']>0 for r in records),
        duplicate_vertex_objects=sum(r['policies']['face']['stats']['coincident_extra_vertices']>0 for r in records),
        faces_min=min(r['policies']['face']['stats']['faces'] for r in records),
        faces_max=max(r['policies']['face']['stats']['faces'] for r in records))
    (out/'audit.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('records','selected_ids')}, indent=2))

if __name__ == '__main__':
    main()
