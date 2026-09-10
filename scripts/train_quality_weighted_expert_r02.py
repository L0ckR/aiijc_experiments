"""Label-staged CPU quality-only weighting over frozen DINO+SigLIP views."""
from __future__ import annotations
import argparse, copy, hashlib, json, os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score
from src.frozen_view_head import FrozenViewHead
from src.tabular_pipeline import assemble, cleaned_geometry
from src.calibration_thresholds import optimize_f1_thresholds
from src.block_calibration_v2 import apply_block_calibration_v2, validate_recipe
from src.config import TARGET_COLUMNS
from scripts.evaluate_dino_dense_depth_extended import transform_geometry

ARMS = ('uniform', 'good_x2', 'rare_good')

def sha(path: str | Path) -> str:
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def read_ids(path: str | Path) -> list[str]:
    frame = pd.read_csv(path, dtype={'item_id': str})
    ids = frame['item_id'].astype(str).tolist()
    if len(ids) != len(set(ids)):
        raise ValueError(f'duplicate cache IDs: {path}')
    return ids

def select_cache(cache: str | Path, ids_path: str | Path, ids: list[str], expected_dim: int) -> np.ndarray:
    cache_ids = read_ids(ids_path)
    loc = pd.Index(cache_ids).get_indexer(ids)
    if np.any(loc < 0):
        raise ValueError(f'cache missing manifest IDs: {cache}')
    value = np.asarray(np.load(cache, mmap_mode='r')[loc], dtype=np.float32)
    if value.shape != (len(ids), 6, expected_dim) or not np.isfinite(value).all():
        raise ValueError(f'bad frozen cache: {cache}')
    norm = np.linalg.norm(value, axis=-1, keepdims=True)
    if np.any(norm <= 0) or not np.isfinite(norm).all():
        raise ValueError(f'nonpositive per-view norm: {cache}')
    return value / norm

def visual_and_neighbors(dino: np.ndarray, siglip: np.ndarray, train_n: int) -> tuple[np.ndarray, np.ndarray]:
    if dino.shape[:2] != siglip.shape[:2] or dino.shape[1] != 6:
        raise ValueError('six-view cache shape mismatch')
    views = np.concatenate([dino, siglip], axis=-1) / np.sqrt(2.0)
    d = dino.mean(axis=1); d /= np.linalg.norm(d, axis=1, keepdims=True)
    s = siglip.mean(axis=1); s /= np.linalg.norm(s, axis=1, keepdims=True)
    descriptor = np.concatenate([d, s], axis=1) / np.sqrt(2.0)
    references = descriptor[:train_n]
    sim = references @ references.T
    np.fill_diagonal(sim, -np.inf)
    order = np.argsort(-sim, axis=1, kind='stable')[:, :10]
    if order.shape != (train_n, 10) or np.any(order == np.arange(train_n)[:, None]):
        raise AssertionError('self-excluded train neighbors')
    return views.astype(np.float32), order.astype(np.int32)

def quality_weights(quality: np.ndarray, neighbor_index: np.ndarray) -> dict[str, np.ndarray]:
    q = np.asarray(quality, dtype=np.int8)
    if q.ndim != 1 or not np.isin(q, [0, 1]).all() or neighbor_index.shape != (len(q), 10):
        raise ValueError('quality/neighbor schema')
    good = q.astype(bool)
    if not good.any():
        raise ValueError('no good training rows')
    uniform = np.ones(len(q), dtype=np.float32)
    good_x2 = np.where(good, 2.0, 1.0).astype(np.float64)
    good_x2 /= good_x2.mean()
    neighbor_good = q[neighbor_index].mean(axis=1)
    rare = np.ones(len(q), dtype=np.float64)
    rare[good] = 2.0 - neighbor_good[good]
    rare[good] *= good.sum() / rare[good].sum()  # mean 1 among positives; bad mass remains one.
    if not np.isfinite(rare).all() or not np.isclose(rare[good].mean(), 1.0):
        raise AssertionError('rare-good normalization')
    return {'uniform': uniform, 'good_x2': good_x2.astype(np.float32), 'rare_good': rare.astype(np.float32)}

def fixed_orders(seed: int, count: int, epochs: int) -> list[np.ndarray]:
    gen = torch.Generator().manual_seed(seed)
    return [torch.randperm(count, generator=gen).numpy().astype(np.int32) for _ in range(epochs)]

def threshold_recipe(y: np.ndarray, p: np.ndarray) -> dict:
    threshold = float(optimize_f1_thresholds(np.asarray(y, dtype=np.int8)[:, None], np.asarray(p, dtype=np.float64)[:, None])[0])
    return {'schema': 'ai_challenge.quality_threshold', 'version': 2, 'target_column': TARGET_COLUMNS[-1], 'threshold': threshold, 'fit_rows': int(len(y)), 'method': 'src.calibration_thresholds.optimize_f1_thresholds'}

def quality_stats(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    b = np.asarray(p >= threshold, dtype=np.uint8)
    yy = np.asarray(y, dtype=np.uint8)
    tp, fp, fn = int(np.sum((yy == 1) & (b == 1))), int(np.sum((yy == 0) & (b == 1))), int(np.sum((yy == 1) & (b == 0)))
    return {'ap_raw': float(average_precision_score(yy, p)), 'f1': float(f1_score(yy, b, zero_division=0)), 'tp': tp, 'fp': fp, 'fn': fn, 'positives': int(yy.sum()), 'binary_positive': int(b.sum())}

def predict(model: FrozenViewHead, views: np.ndarray, geometry: np.ndarray) -> np.ndarray:
    model.eval(); out = []
    with torch.inference_mode():
        for index in range(0, len(views), 64):
            p = torch.sigmoid(model(torch.from_numpy(views[index:index+64]), torch.from_numpy(geometry[index:index+64]))).cpu().numpy().reshape(-1)
            out.append(p)
    result = np.concatenate(out)
    if not np.isfinite(result).all() or np.any((result < 0) | (result > 1)):
        raise ValueError('invalid quality probabilities')
    return result

def main() -> None:
    arg = argparse.ArgumentParser(); arg.add_argument('--config', type=Path, required=True); args = arg.parse_args()
    cfg = json.loads(args.config.read_text())
    expected = {'epochs':8,'batch_size':64,'learning_rate':.0005,'weight_decay':.01,'threads':4,'width':128,'seeds':[42,43],'arms':list(ARMS)}
    if cfg['recipe'] != expected: raise ValueError('fixed recipe mismatch')
    required = {cfg[k] for k in ['manifest','labels','dino_cache','dino_ids','siglip_cache','siglip_ids','geometry_preprocessing','depth4_seed42','depth4_seed43','depth4_seed42_calibration','depth4_seed43_calibration']}
    required.update(['scripts/train_quality_weighted_expert_r02.py','src/frozen_view_head.py','src/tabular_pipeline.py','src/calibration_thresholds.py','src/block_calibration_v2.py','src/config.py','scripts/evaluate_dino_dense_depth_extended.py',*[str(Path(cfg['data_root']) / f'train_{x}.csv') for x in ['features','topology','stat_v1']]])
    if not required.issubset(cfg['input_sha256']): raise ValueError('missing required input pins')
    for p, digest in cfg['input_sha256'].items():
        if sha(p) != digest: raise ValueError('changed pin: ' + p)
    torch.set_num_threads(cfg['recipe']['threads'])
    if torch.get_num_threads() != 4: raise RuntimeError('CPU thread contract')
    out, models = Path(cfg['output']), Path(cfg['models'])
    if out.exists() or models.exists(): raise FileExistsError('fresh output/model paths required')
    parts = json.loads(Path(cfg['manifest']).read_text())['parts']; ids = {k: parts[k]['ids'] for k in ('train','calibration','screen')}; all_ids = sum(ids.values(), [])
    if [len(ids[k]) for k in ids] != [1553,500,1021] or len(all_ids) != len(set(all_ids)) != 3074: raise ValueError('manifest contract')
    # Only the training target enters before every arm's raw cal/screen output is frozen.
    labels = pd.read_csv(cfg['labels'], dtype={'item_id':str}).set_index('item_id')
    if labels.index.duplicated().any(): raise ValueError('duplicate label IDs')
    ytrain = labels.loc[ids['train'], TARGET_COLUMNS[-1]].to_numpy(dtype=np.float64)
    if not np.isin(ytrain, [0., 1.]).all(): raise ValueError('quality must be binary before casting')
    ytrain = ytrain.astype(np.int8); del labels
    tr, ca, sc = np.arange(1553), np.arange(1553,2053), np.arange(2053,3074)
    dino = select_cache(cfg['dino_cache'], cfg['dino_ids'], all_ids, 1536)
    siglip = select_cache(cfg['siglip_cache'], cfg['siglip_ids'], all_ids, 2304)
    views, neighbors = visual_and_neighbors(dino, siglip, len(tr))
    weights = quality_weights(ytrain, neighbors)
    frame = cleaned_geometry(assemble(Path(cfg['data_root']), 'train')[0])
    scaler = json.loads(Path(cfg['geometry_preprocessing']).read_text())
    geometry = transform_geometry(frame, all_ids, scaler)
    if geometry.shape != (3074,766): raise ValueError('geometry schema')
    positive_weight = torch.tensor(np.sqrt((len(tr)-ytrain.sum()) / max(ytrain.sum(),1)).clip(.75,6), dtype=torch.float32)
    out.mkdir(parents=True); models.mkdir(parents=True)
    np.savez_compressed(out/'train_neighbors.npz', item_id=np.asarray(ids['train'],dtype='U'), neighbor_index=neighbors, neighbor_item_id=np.asarray(ids['train'],dtype='U')[neighbors], train_quality=ytrain, **{f'{arm}_weight':w for arm,w in weights.items()})
    records=[]; fitted={}; saved={'cal_ids':np.asarray(ids['calibration'],dtype='U'),'screen_ids':np.asarray(ids['screen'],dtype='U')}; start=time.monotonic()
    for seed in cfg['recipe']['seeds']:
        torch.manual_seed(seed); np.random.seed(seed)
        prototype = FrozenViewHead(3840, 766, targets=1, width=128)
        initial = copy.deepcopy(prototype.state_dict())
        orders = fixed_orders(seed, len(tr), 8)
        orders_path = out/f'seed{seed}_orders.npz'; np.savez_compressed(orders_path, **{f'epoch{i+1}':order for i,order in enumerate(orders)})
        init_sha = hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in initial.values())).hexdigest()
        for arm in ARMS:
            torch.manual_seed(seed); np.random.seed(seed)
            model = FrozenViewHead(3840, 766, targets=1, width=128); model.load_state_dict(initial)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.0005, weight_decay=.01)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=8)
            train_weight = torch.from_numpy(weights[arm])
            history=[]
            for epoch, order in enumerate(orders, 1):
                model.train(); losses=[]
                for start_i in range(0,len(order),64):
                    take=order[start_i:start_i+64]; optimizer.zero_grad(set_to_none=True)
                    logits=model(torch.from_numpy(views[take]),torch.from_numpy(geometry[take])).reshape(-1)
                    raw=torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.from_numpy(ytrain[take]).float(), pos_weight=positive_weight, reduction='none')
                    loss=(raw*train_weight[take]).mean()
                    if not torch.isfinite(loss): raise ValueError('nonfinite loss')
                    loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True); optimizer.step(); losses.append(float(loss.detach()))
                scheduler.step(); history.append(float(np.mean(losses)))
            ck = models/f'{arm}_seed{seed}.pt'
            torch.save({'model':model.state_dict(),'seed':seed,'arm':arm,'image_dim':3840,'geometry_dim':766,'targets':1,'width':128,'epochs':8,'training_ids':ids['train'],'geometry_preprocessing':scaler,'positive_weight':float(positive_weight),'train_weight':weights[arm],'initial_sha256':init_sha,'orders_sha256':sha(orders_path),'config_sha256':sha(args.config)}, ck)
            pcal, psc = predict(model, views[ca], geometry[ca]), predict(model, views[sc], geometry[sc])
            restored=FrozenViewHead(3840,766,targets=1,width=128); state=torch.load(ck,map_location='cpu',weights_only=False); restored.load_state_dict(state['model'])
            rcal,rsc=predict(restored,views[ca],geometry[ca]),predict(restored,views[sc],geometry[sc])
            max_abs=float(max(np.abs(pcal-rcal).max(),np.abs(psc-rsc).max()))
            if max_abs != 0.: raise AssertionError('CPU serialized replay expected exact zero')
            rec={'seed':seed,'arm':arm,'checkpoint':str(ck),'checkpoint_sha256':sha(ck),'initial_sha256':init_sha,'orders_sha256':sha(orders_path),'cpu_reload_replay_max_abs':max_abs,'loss_history':history,'weight_summary':{'mean_all':float(weights[arm].mean()),'mean_good':float(weights[arm][ytrain==1].mean()),'mean_bad':float(weights[arm][ytrain==0].mean())}}
            fitted[(seed,arm)]={'pcal':pcal,'psc':psc,'record':rec}
            saved.update({f'{arm}_seed{seed}_p_cal':pcal,f'{arm}_seed{seed}_p_screen':psc})
    # All six raw tensors are now immutable before calibration or screen targets enter.
    np.savez_compressed(out/'raw_outputs_before_held_labels.npz', **saved)
    labels = pd.read_csv(cfg['labels'], dtype={'item_id':str}).set_index('item_id')
    ycal=labels.loc[ids['calibration'],TARGET_COLUMNS[-1]].to_numpy(dtype=np.int8)
    recipes={}; splices={}
    for seed in cfg['recipe']['seeds']:
        source=np.load(cfg[f'depth4_seed{seed}'],allow_pickle=False)
        try:
            if source['item_id'].astype(str).tolist()!=ids['calibration']+ids['screen']:raise ValueError('depth4 prediction ID order')
            source_p=source['probability'];source_b=source['prediction'].astype(np.uint8)
        finally:source.close()
        source_recipe=validate_recipe(json.loads(Path(cfg[f'depth4_seed{seed}_calibration']).read_text()))
        if not np.array_equal(apply_block_calibration_v2(source_p,source_p[:,:10],source_recipe),source_b):raise ValueError('depth4 binary replay')
        for arm in ARMS:
            pcal,psc=fitted[(seed,arm)]['pcal'],fitted[(seed,arm)]['psc'];recipe=threshold_recipe(ycal,pcal);binary=(psc>=recipe['threshold']).astype(np.uint8)
            splice=source_b[500:].copy();splice[:,-1]=binary
            if not np.array_equal(splice[:,:10],source_b[500:,:10]):raise AssertionError('defect binary changed')
            recipes[(seed,arm)]=recipe;splices[(seed,arm)]=splice
            saved.update({f'{arm}_seed{seed}_b_screen':binary,f'{arm}_seed{seed}_spliced_b_screen':splice})
    np.savez_compressed(out/'frozen_binaries_before_screen_labels.npz',screen_ids=saved['screen_ids'],**{k:v for k,v in saved.items() if k.endswith('_b_screen')})
    yscreen=labels.loc[ids['screen'],TARGET_COLUMNS[-1]].to_numpy(dtype=np.int8)
    for seed in cfg['recipe']['seeds']:
        for arm in ARMS:
            rec=fitted[(seed,arm)]['record'];psc=fitted[(seed,arm)]['psc'];recipe=recipes[(seed,arm)];splice=splices[(seed,arm)]
            rec.update({'threshold_recipe':recipe,'quality':quality_stats(yscreen,psc,recipe['threshold']),'spliced_quality':quality_stats(yscreen,splice[:,-1],.5),'exact_original_ten_defect_binaries':True})
            records.append(rec)
    saved.update({'cal_quality':ycal,'screen_quality':yscreen})
    np.savez_compressed(out/'predictions.npz', **saved)
    result={'status':'completed','fits':6,'records':records,'neighbor_artifact':'train_neighbors.npz','predictions_sha256':sha(out/'predictions.npz'),'raw_outputs_sha256':sha(out/'raw_outputs_before_held_labels.npz'),'frozen_binaries_sha256':sha(out/'frozen_binaries_before_screen_labels.npz'),'config_sha256':sha(args.config),'input_sha256':cfg['input_sha256'],'seconds':time.monotonic()-start,'protocol':'All six raw outputs frozen before calibration labels; all six recipes/binaries frozen before screen labels. Direct quality threshold uses calibration500 only; exact replayed depth4 ten-defect binaries are preserved.','limitations':['All weights and neighbor labels use train1553 only; no calibration/screen IDs are references.','Uniform is the matched weighting control. The historical DINO depth4 model is an external splice control, not the same architecture.','Screen is reused development evidence; seeds share the same data and are not independent datasets.']}
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__ == '__main__': main()
