"""Bounded CPU-only audit. Never downloads weights or initializes CUDA."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '2'
import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
from pathlib import Path
import resource
import sys
import time
import numpy as np
import torch
import timm
import yaml
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.single19_pointsam_cpu import raw_points, source_grouping
from src.paths import build_file_index

META = Path('reports/single19_pointsam_candidate/metadata')
SOURCE = META/'pc_sam__model__common.py'


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.asarray(a).tobytes())
    return h.hexdigest()


def main():
    out = Path('reports/single19_pointsam_cpu')
    out.mkdir(exist_ok=True)
    original = json.loads(Path('reports/single19_pointsam_candidate/decision.json').read_text())
    for name, wanted in original['metadata_sha256'].items():
        assert hashlib.sha256((Path('reports/single19_pointsam_candidate')/name).read_bytes()).hexdigest() == wanted, name
    config = yaml.safe_load((META/'configs__model__default.yaml').read_text())
    patch = config['pc_encoder']['patch_embed']
    assert [patch['num_patches'], patch['patch_size']] == [1024, 256]
    assert 'group_number=512' in (META/'README.md').read_text() and 'group_size=64' in (META/'README.md').read_text()
    dependency = {'torch': torch.__version__, 'timm': timm.__version__, 'cuda_devices_hidden': os.environ['CUDA_VISIBLE_DEVICES']=='', 'cuda_initialized_before':torch.cuda.is_initialized()}
    for name in ('torkit3d', 'apex', 'torch_cluster'):
        dependency[name] = {'find_spec': importlib.util.find_spec(name) is not None}
        try:
            dependency[name]['version'] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            dependency[name]['version'] = None
    from timm.models.eva import EvaAttention, eva02_large_patch14_448
    attention_source = inspect.getsource(EvaAttention)
    factory_source = inspect.getsource(eva02_large_patch14_448)
    (out/'installed_eva_attention.py.txt').write_text(attention_source)
    (out/'installed_eva_factory.py.txt').write_text(factory_source)
    dependency['installed_eva_has_sdpa'] = 'scaled_dot_product_attention' in attention_source
    dependency['installed_eva_has_dense_branch'] = 'q @ k.transpose' in attention_source
    prior = json.loads(Path('reports/single19_dora_raw_policy/audit.json').read_text())['records']
    selected = []
    for label in ('intersection', 'open', 'noisy'):
        for r in [r for r in prior if r['labels'][label]][:2]:
            if r['item_id'] not in {x['item_id'] for x in selected}:
                selected.append(r)
    for r in sorted(prior, key=lambda r: -r['policies']['face']['stats']['faces']):
        if len(selected) < 8 and r['item_id'] not in {x['item_id'] for x in selected}:
            selected.append(r)
    assert len(selected)==8 and all(r['fold']==2 for r in selected)
    index = build_file_index('data/AIC_data/train', '.npz')
    records = []
    start_all = time.monotonic()
    for row in selected:
        item = row['item_id']
        with np.load(index[item], allow_pickle=False) as z:
            v, f = z['vertices'], z['faces']
        before = digest(v, f)
        start = time.monotonic()
        xyz, rgb, stats = raw_points(v, f, item)
        np.random.seed(1229)
        np.random.random(397)
        x2, r2, s2 = raw_points(v, f, item)
        assert np.array_equal(xyz,x2) and np.array_equal(rgb,r2) and stats==s2
        assert before==digest(v,f)
        record = dict(item_id=item, fold=2, labels=row['labels'], topology=row['policies']['face']['stats'],
            source_sha256=hashlib.sha256(index[item].read_bytes()).hexdigest(), raw_arrays_sha256=before,
            raw_arrays_unchanged=True, adapter_deterministic=True, adapter_seconds_two_calls=time.monotonic()-start,
            xyz_shape=list(xyz.shape), rgb_shape=list(rgb.shape), point_hash=digest(xyz,rgb),
            max_normalized_radius=float(np.linalg.norm(xyz,axis=1).max()), max_abs_center=float(np.abs(xyz.mean(0)).max()),
            finite=bool(np.isfinite(xyz).all() and np.isfinite(rgb).all()), stats=stats, grouping={})
        for label, groups, neighbors in [('config',1024,256),('readme',512,64)]:
            start = time.monotonic()
            output = source_grouping(xyz,rgb,groups,neighbors,SOURCE)
            first_seconds = time.monotonic()-start
            again = source_grouping(xyz,rgb,groups,neighbors,SOURCE)
            assert all(torch.equal(output[k],again[k]) for k in output)
            assert torch.isfinite(output['features']).all()
            assert torch.all(output['features'][...,3:]==torch.tensor(.4))
            inds = output['knn_idx'].numpy()
            delta = output['features'][...,:3].numpy()
            record['grouping'][label] = dict(groups=groups, neighbors=neighbors,
                feature_shape=list(output['features'].shape), seconds_first=first_seconds,
                seconds_two_calls=time.monotonic()-start, deterministic=True, native_fps=False,
                hash=digest(output['features'],output['fps_idx'],output['knn_idx']),
                unique_fps_centers=int(np.unique(output['fps_idx']).size),
                point_neighbor_coverage=float(np.unique(inds).size/len(xyz)),
                mean_patch_radius=float(np.linalg.norm(delta,axis=-1).max(-1).mean()),
                grouping_bytes=output['features'].numel()*4 + output['knn_idx'].numel()*8,
                process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
        records.append(record)
        print(item, 'passed', flush=True)
    dependency['cuda_initialized_after'] = torch.cuda.is_initialized()
    assert not dependency['cuda_initialized_before'] and not dependency['cuda_initialized_after']
    result=dict(scope='8 bounded raw fold2 train meshes,<=100000 faces,10k points; pinned KNNGrouper CPU with explicit NumPy reference FPS substitution',
        processed=8, no_weights=True, no_gpu=True, no_colab=True, native_equivalence=False,
        seconds=time.monotonic()-start_all, peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
        dependencies=dependency, grouping_discrepancy={'config':[1024,256],'readme':[512,64],'resolved_as':'keep both labelled; checkpoint tensor shapes cannot determine training grouping'},
        records=records, source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path('src/single19_pointsam_cpu.py'),Path('scripts/single19_pointsam_cpu_audit.py'),Path('tests/test_single19_pointsam_cpu.py'),SOURCE]})
    (out/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='records'},indent=2))

if __name__=='__main__':
    main()
