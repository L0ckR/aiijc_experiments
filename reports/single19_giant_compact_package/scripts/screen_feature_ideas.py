"""Cheap matched feature ablations; screening is not final validation."""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.data import WeightedRandomSampler
from src.config import TARGET_COLUMNS
from src.frozen_view_head import FrozenViewHead, FrozenQueryHead, mixup_features, metric_label_weights
from src.frozen_view_head import generalized_binary_loss
from src.frozen_view_head import symmetric_bernoulli_kl
from src.frozen_view_head import ModalityLayerNorm
from src.frozen_view_head import quality_bound_penalty
from src.metrics import competition_score, enforce_quality_consistency, optimize_quality_blend
from src.tabular_pipeline import FeatureCleaner, assemble, cleaned_geometry
from src.view_relations import view_relations
from src.quality_ranking import quality_ranking_loss


def sample(indices, y, count, seed):
    if count >= len(indices):
        return np.asarray(indices)
    splitter = MultilabelStratifiedShuffleSplit(n_splits=1, train_size=count, test_size=None, random_state=seed)
    selected, _ = next(splitter.split(np.zeros((len(indices), 1)), y[indices]))
    return np.asarray(indices)[selected]


def make_ema(model, decay):
    if not np.isfinite(decay) or not 0 <= decay < 1:
        raise ValueError('EMA decay must be finite in [0,1)')
    if decay == 0:return None
    from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
    return AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(decay), use_buffers=True)


def screening_split(y, folds, seed=2026, expanded=False):
    train = sample(np.flatnonzero(folds == 2), y, 1536, seed)
    pool = sample(np.flatnonzero(folds == 1), y, 1536, seed)
    calibration = sample(pool, y, 512, seed + 1)
    screen = np.setdiff1d(pool, calibration)
    if expanded:
        train = np.flatnonzero(folds == 2)
        screen = np.setdiff1d(np.flatnonzero(folds == 1), calibration)
    return train, calibration, screen


def masked_geometry(values, columns, allowed):
    """Keep identical architecture/initialization across ablations."""
    mask = np.array([c in allowed for c in columns], dtype=np.float32)
    return values * mask


def fill_inactive_geometry(values, columns, allowed, auxiliary):
    slots=np.flatnonzero([c not in allowed for c in columns])[:auxiliary.shape[1]]
    if len(slots)!=auxiliary.shape[1] or len(values)!=len(auxiliary):
        raise ValueError('Not enough inactive columns or wrong auxiliary rows')
    result=values.copy();result[:,slots]=auxiliary
    return result,slots.tolist()


def missingness_features(frame, train):
    missing = frame.isna().to_numpy(np.float32)
    varying = missing[train].std(0) > 0
    return missing[:, varying], frame.columns[varying].tolist()


def asinh_geometry(values, train):
    """Compress long tails, retaining signs; fit every statistic on train only."""
    scale=np.median(np.abs(values[train]),axis=0).clip(1e-6)
    transformed=np.arcsinh(values.astype(np.float64)/scale)
    mean=transformed[train].mean(0);std=transformed[train].std(0).clip(1e-6)
    return np.clip((transformed-mean)/std,-10,10).astype(np.float32),dict(scale=scale,mean=mean,std=std)


def load_spatial_cache(path, ids, train):
    """Strict ID alignment and train-only scaling of label-free mesh features."""
    path = Path(path)
    meta = json.loads((path / 'complete.json').read_text())
    with np.load(path / 'features.npz', allow_pickle=False) as data:
        keys = pd.Index(data['ids'].astype(str))
        values = data['features'].astype(np.float32)
    if not keys.is_unique or values.ndim != 2 or values.shape[0] != len(keys) or values.shape[1] not in (10,60,120,1152,1280,2048):
        raise ValueError('Invalid spatial cache IDs or shape')
    if meta['rows'] != len(keys) or meta['shape'] != list(values.shape) or not np.isfinite(values).all():
        raise ValueError('Incomplete or nonfinite spatial cache')
    positions = keys.get_indexer(ids)
    if (positions < 0).any():raise ValueError('Missing spatial feature IDs')
    values = values[positions]
    mean = values[train].mean(0)
    std = values[train].std(0).clip(1e-6)
    return np.clip((values-mean)/std, -10, 10), {'mean':mean, 'std':std}


def compress_auxiliary(values, train, components):
    from sklearn.decomposition import PCA
    from threadpoolctl import threadpool_limits
    if not 1<=components<=min(len(train),values.shape[1]):raise ValueError('Invalid auxiliary PCA dimension')
    with threadpool_limits(limits=4):
        pca=PCA(n_components=components,svd_solver='randomized',random_state=42).fit(values[train])
        result=pca.transform(values).astype(np.float32)
    mean=result[train].mean(0);std=result[train].std(0).clip(1e-6)
    return np.clip((result-mean)/std,-10,10),dict(pca_mean=pca.mean_,pca_components=pca.components_,
        projected_mean=mean,projected_std=std,pca_variance=pca.explained_variance_ratio_)


def mask_descriptor(images, mode):
    if images.shape[-1] % 2:
        raise ValueError('Descriptor requires two equal halves')
    result = images.copy()
    half = result.shape[-1] // 2
    if mode == 'pooled':result[..., half:] = 0
    elif mode == 'patch':result[..., :half] = 0
    elif mode != 'both':raise ValueError('Unknown descriptor mode')
    return result


def standardize_visual_features(images,train):
    """Channel-wise normalization fitted only to training objects and views."""
    mean=images[train].mean(axis=(0,1),keepdims=True)
    std=images[train].std(axis=(0,1),keepdims=True).clip(1e-6)
    return np.clip((images-mean)/std,-10,10),mean,std


def concatenate_encoders(primary,secondary):
    """Keep pooled and patch halves identifiable, preserving object/view axes."""
    if primary.shape[:2]!=secondary.shape[:2] or primary.shape[-1]%2 or secondary.shape[-1]%2:
        raise ValueError('Encoder features must align and contain two equal halves')
    a=primary.shape[-1]//2;b=secondary.shape[-1]//2
    return np.concatenate([primary[...,:a],secondary[...,:b],primary[...,a:],secondary[...,b:]],axis=-1)


def select_training_views(images,count,generator):
    if not 2<=count<=images.shape[1]:raise ValueError('Require at least two training views')
    if count==images.shape[1]:return images
    indices=torch.randperm(images.shape[1],generator=generator)[:count].sort().values
    return images[:,indices]


def quality_sampling_weights(targets):
    labels=targets[:,-1].astype(int)
    counts=np.bincount(labels,minlength=2)
    if np.any(counts==0):raise ValueError('Quality balancing requires both classes')
    return 1./counts[labels]


def mask_earlier_blocks(images,blocks):
    if blocks<2 or images.shape[-1]%(2*blocks):raise ValueError('Expected multi-block descriptor')
    result=np.zeros_like(images);width=images.shape[-1]//(2*blocks);half=images.shape[-1]//2
    result[...,half-width:half]=images[...,half-width:half]
    result[...,-width:]=images[...,-width:]
    return result


def feature_variants(campaign, groups, selected, columns):
    if campaign == 'local_increment':
        return {'selected': selected,
                'selected_local': list(dict.fromkeys(selected + groups['local']))}
    if campaign == 'groups':
        return {'base': groups['base'], **{
            'base_' + group: list(dict.fromkeys(groups['base'] + groups[group]))
            for group in ['tri', 'render', 'topology', 'local', 'ratio']}}
    return {'images_only': [], 'base': groups['base'], 'selected': selected, 'all': columns}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', default='data/dinov2_b336')
    parser.add_argument('--secondary-cache',help='Optional second frozen encoder; one jointly trained head, no prediction averaging')
    parser.add_argument('--weight-decay',type=float,default=.01)
    parser.add_argument('--zero-primary',action='store_true',help='Matched two-encoder control: zero primary descriptors before fusion')
    parser.add_argument('--spatial-cache')
    parser.add_argument('--spatial-fill-inactive',action='store_true')
    parser.add_argument('--spatial-components',type=int,default=0)
    parser.add_argument('--separate-fusion-norm', action='store_true')
    parser.add_argument('--count-loss',type=float,default=0.)
    parser.add_argument('--count-control',action='store_true')
    parser.add_argument('--missing-indicators',action='store_true')
    parser.add_argument('--zero-missing-indicators',action='store_true')
    parser.add_argument('--zero-spatial',action='store_true')
    parser.add_argument('--split-manifest', help='Exact fixed split for a screening-only feature cache')
    parser.add_argument('--output', required=True)
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--ema-decay', type=float, default=0.)
    parser.add_argument('--quality-bound-weight',type=float,default=0.)
    parser.add_argument('--quality-rank-weight',type=float,default=0.)
    parser.add_argument('--geometry-film', action='store_true')
    parser.add_argument('--film-control', action='store_true')
    parser.add_argument('--head-width',type=int,default=256)
    parser.add_argument('--head-type',choices=['attention','query'],default='attention')
    parser.add_argument('--train-views',type=int,default=6)
    parser.add_argument('--balance-quality',action='store_true')
    parser.add_argument('--robust-gce',action='store_true')
    parser.add_argument('--rdrop',type=float,default=0.)
    parser.add_argument('--two-pass-control',action='store_true',help='Average two dropout BCE losses without KL penalty')
    parser.add_argument('--learning-rate', type=float, default=5e-4)
    parser.add_argument('--metric-loss', action='store_true')
    parser.add_argument('--last-layer-only', action='store_true',help='Zero earlier block descriptors with unchanged architecture')
    parser.add_argument('--view-relations', action='store_true')
    parser.add_argument('--zero-view-relations', action='store_true', help='Matched architecture control with new relation columns zeroed')
    parser.add_argument('--dropout', type=float, default=.35)
    parser.add_argument('--view-positions', action='store_true')
    parser.add_argument('--mixup-alpha', type=float, default=0.)
    parser.add_argument('--no-geometry-layernorm', action='store_true')
    parser.add_argument('--positive-weight', choices=['sqrt', 'none'], default='sqrt')
    parser.add_argument('--geometry-normalization', choices=['standard', 'quantile','asinh'], default='standard')
    parser.add_argument('--descriptor', choices=['both', 'pooled', 'patch'], default='both')
    parser.add_argument('--standardize-images',action='store_true')
    parser.add_argument('--variants', nargs='+', help='Run only these variants from the campaign')
    parser.add_argument('--expanded', action='store_true', help='Full fold-2 training and remaining fold-1 screening; retain calibration IDs')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43])
    parser.add_argument('--campaign', choices=['broad', 'groups', 'local_increment'], default='broad')
    args = parser.parse_args()
    if not np.isfinite(args.weight_decay) or args.weight_decay<0:
        raise ValueError('Weight decay must be finite and nonnegative')
    if args.zero_primary and not args.secondary_cache:
        raise ValueError('Zero primary requires a second encoder')
    if args.spatial_fill_inactive and (not args.spatial_cache or args.missing_indicators or args.view_relations):
        raise ValueError('Inactive-slot probe requires spatial cache without other auxiliary groups')
    if not np.isfinite(args.quality_bound_weight) or args.quality_bound_weight<0:raise ValueError('Invalid quality bound weight')
    if args.film_control and not args.geometry_film:raise ValueError('FiLM control requires FiLM')
    if args.geometry_film and args.head_type!='attention':raise ValueError('FiLM requires attention head')
    if not np.isfinite(args.ema_decay) or not 0<=args.ema_decay<1:raise ValueError('Invalid EMA decay')
    if args.spatial_components<0 or (args.spatial_components and not args.spatial_cache):raise ValueError('Auxiliary PCA requires cache and positive dimension')
    if args.zero_missing_indicators and not args.missing_indicators:raise ValueError('Zero missing indicators requires indicators')
    if not np.isfinite(args.count_loss) or args.count_loss<0:raise ValueError('Count loss must be finite and nonnegative')
    if args.count_loss or args.count_control:
        if args.head_type!='attention' or args.mixup_alpha or args.rdrop or args.two_pass_control:
            raise ValueError('Count probe requires attention head without mixup or two-pass losses')
    if args.separate_fusion_norm and args.head_type != 'attention':raise ValueError('Separate fusion norm requires attention head')
    if args.zero_spatial and not args.spatial_cache:raise ValueError('Zero spatial requires spatial cache')
    if args.head_width<1:raise ValueError('Head width must be positive')
    if not np.isfinite(args.quality_rank_weight) or args.quality_rank_weight<0:raise ValueError('Invalid quality ranking weight')
    if args.quality_rank_weight and args.mixup_alpha:raise ValueError('Quality ranking requires unmixed binary labels')
    if not np.isfinite(args.rdrop) or args.rdrop<0:raise ValueError('R-Drop weight must be finite and nonnegative')
    if (args.rdrop or args.two_pass_control) and args.robust_gce:raise ValueError('Evaluate R-Drop independently from robust GCE')
    if args.head_type=='query' and args.view_positions:raise ValueError('Query head has no view positions')
    if not 2<=args.train_views<=6:raise ValueError('Training view count must be 2..6')
    if args.train_views!=6 and args.view_positions:raise ValueError('View sampling does not support positional head')
    if args.zero_view_relations and not args.view_relations:raise ValueError('Zero relations requires --view-relations')
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError('Learning rate must be finite and positive')
    if args.mixup_alpha < 0:raise ValueError('Mixup alpha must be nonnegative')
    if not 0 <= args.dropout < 1:
        raise ValueError('Dropout must be in [0, 1)')
    out = Path(args.output)
    if out.exists():
        raise FileExistsError('Fresh screening output required')
    started = time.monotonic()
    root = Path('data/AIC_data'); cache = Path(args.cache)
    from src.pretrained_policy import require_open_weights
    require_open_weights(json.loads((cache/'config.json').read_text())['backbone'])
    labels = pd.read_csv(root / 'train.csv', dtype={'item_id': str}).set_index('item_id')
    ids = pd.read_csv(cache / 'train_ids.csv', dtype={'item_id': str}).item_id
    complete = json.loads((cache / 'train_complete.json').read_text())
    expected=set(labels.index)
    split_ids=None
    if args.split_manifest:
        if args.expanded:raise ValueError('Explicit split and automatic expansion cannot be combined')
        supplied=json.loads(Path(args.split_manifest).read_text())
        split_ids=[supplied['parts'][p]['ids'] for p in ['train','calibration','screen']]
        flat=sum(split_ids,[]);expected=set(flat)
        if len(flat)!=len(expected) or not expected.issubset(labels.index):raise ValueError('Invalid split IDs')
    if not ids.is_unique or set(ids) != expected or complete['rows'] != len(ids):
        raise ValueError('Require complete aligned training cache')
    y = labels.loc[ids, TARGET_COLUMNS].to_numpy(np.float32)
    folds = pd.read_csv('models/folds.csv', dtype={'item_id': str}).set_index('item_id').loc[ids, 'fold'].to_numpy()
    parts = screening_split(y, folds, expanded=args.expanded) if split_ids is None else tuple(
        pd.Index(ids).get_indexer(part) for part in split_ids)
    if split_ids is not None and (not np.all(folds[parts[0]]==2) or
            any(not np.all(folds[p]==1) for p in parts[1:])):raise ValueError('Screen split violates original folds')
    chosen = np.concatenate(parts)
    train, cal, screen = np.split(np.arange(len(chosen)), [len(parts[0]), len(parts[0]) + len(parts[1])])
    images = np.load(cache / 'train.npy', mmap_mode='r')
    if list(images.shape) != complete['shape']:
        raise ValueError('Wrong cache shape')
    images = np.array(images[chosen], dtype=np.float32); y = y[chosen]
    spatial = None
    if args.spatial_cache:
        spatial, spatial_scaler = load_spatial_cache(args.spatial_cache, ids.iloc[chosen], train)
        if args.spatial_components:
            spatial, projection = compress_auxiliary(spatial, train, args.spatial_components)
            spatial_scaler.update(projection)
        if args.zero_spatial:spatial = np.zeros_like(spatial)
    if args.secondary_cache:
        if args.last_layer_only:raise ValueError('Layer masking is not supported with two encoders')
        secondary=Path(args.secondary_cache)
        require_open_weights(json.loads((secondary/'config.json').read_text())['backbone'])
        other_ids=pd.read_csv(secondary/'train_ids.csv',dtype={'item_id':str}).item_id
        other_meta=json.loads((secondary/'train_complete.json').read_text())
        other_raw=np.load(secondary/'train.npy',mmap_mode='r')
        positions=pd.Index(other_ids).get_indexer(ids.iloc[chosen])
        if not other_ids.is_unique or (positions<0).any() or other_meta['rows']!=len(other_ids) or list(other_raw.shape)!=other_meta['shape']:
            raise ValueError('Incomplete or unaligned second encoder cache')
        images=concatenate_encoders(np.zeros_like(images) if args.zero_primary else images,
                                   np.array(other_raw[positions],dtype=np.float32))
    if args.last_layer_only:
        blocks=json.loads((cache/'config.json').read_text()).get('last_blocks',1)
        images=mask_earlier_blocks(images,blocks)
    if not np.isfinite(images).all():
        raise ValueError('Nonfinite cached features')
    images = mask_descriptor(images, args.descriptor)
    visual_scaler=None
    if args.standardize_images:
        images,visual_mean,visual_std=standardize_visual_features(images,train)
        visual_scaler={'mean':visual_mean,'std':visual_std}
    relations=None
    if args.view_relations:
        relations=view_relations(images)
        relation_mean=relations[train].mean(0)
        relation_std=relations[train].std(0).clip(1e-6)
        relations=np.clip((relations-relation_mean)/relation_std,-10,10)
        if args.zero_view_relations:relations=np.zeros_like(relations)
    frame, groups, _ = assemble(root, 'train')
    frame = cleaned_geometry(frame).loc[ids.iloc[chosen]]
    cleaner = FeatureCleaner().fit(frame.iloc[train]); frame = cleaner.transform(frame)
    missing, missing_columns = missingness_features(frame, train)
    median = frame.iloc[train].median().fillna(0)
    values = frame.fillna(median).to_numpy(np.float32)
    mean = values[train].mean(0); std = values[train].std(0).clip(1e-6)
    values = np.clip((values - mean) / std, -10, 10)
    asinh_scaler=None
    if args.geometry_normalization=='asinh':
        values,asinh_scaler=asinh_geometry(frame.fillna(median).to_numpy(np.float32),train)
    if args.geometry_normalization == 'quantile':
        from sklearn.preprocessing import QuantileTransformer
        # Fit un-clipped imputed values; no calibration/screen rows enter fit.
        raw = frame.fillna(median).to_numpy(np.float32)
        transformer = QuantileTransformer(n_quantiles=min(128, len(train)),
            output_distribution='normal', random_state=2026)
        transformer.fit(raw[train])
        values = transformer.transform(raw).astype(np.float32)
    selected = json.loads(Path('models_stat_v1/selection.json').read_text())['columns']
    variants = feature_variants(args.campaign, groups, selected, cleaner.columns)
    if args.variants:
        if not set(args.variants).issubset(variants):
            raise ValueError('Unknown campaign variant')
        variants = {name: variants[name] for name in args.variants}
    reference_name = next(iter(variants))
    out.mkdir(parents=True)
    if asinh_scaler is not None:np.savez_compressed(out/'geometry_asinh_scaler.npz',**asinh_scaler)
    if spatial is not None:np.savez_compressed(out/'spatial_scaler.npz', **spatial_scaler)
    if visual_scaler is not None:np.savez_compressed(out/'visual_scaler.npz',**visual_scaler)
    manifest = {'config': vars(args), 'split_seed': 2026, 'parts': {},
        'note': 'Screening only; fold 0 excluded. Fixed final epoch, thresholds fit on calibration only. Historical feature selection used fold 1; this is not a pristine holdout.'}
    for name, indices in zip(['train', 'calibration', 'screen'], parts):
        manifest['parts'][name] = {'ids': ids.iloc[indices].tolist(),
            'positive_counts': dict(zip(TARGET_COLUMNS, labels.loc[ids.iloc[indices], TARGET_COLUMNS].sum().astype(int).tolist()))}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    torch.set_num_threads(4)
    records = []; predictions = {}
    for seed in args.seeds:
        for name, allowed in variants.items():
            run_start = time.monotonic(); torch.manual_seed(seed)
            mix_rng = np.random.default_rng(seed)
            mix_generator = torch.Generator().manual_seed(seed)
            view_generator = torch.Generator().manual_seed(seed+17)
            g = masked_geometry(values, cleaner.columns, set(allowed))
            if args.missing_indicators:
                indicators=masked_geometry(missing, missing_columns, set(allowed))
                if args.zero_missing_indicators:indicators=np.zeros_like(indicators)
                g=np.concatenate([g,indicators],axis=1)
            if relations is not None:g=np.concatenate([g,relations],axis=1)
            spatial_slots=[]
            if spatial is not None:
                if args.spatial_fill_inactive:g,spatial_slots=fill_inactive_geometry(g,cleaner.columns,set(allowed),spatial)
                else:g=np.concatenate([g,spatial],axis=1)
            model = (FrozenQueryHead(images.shape[-1],g.shape[-1],width=args.head_width) if args.head_type=='query' else
                FrozenViewHead(images.shape[-1], g.shape[-1], width=args.head_width,view_positions=args.view_positions,
                               geometry_film=args.geometry_film,film_control=args.film_control))
            if args.no_geometry_layernorm:model.geometry[0] = torch.nn.Identity()
            if args.separate_fusion_norm:model.global_head[0] = ModalityLayerNorm(3*args.head_width, 128)
            if args.count_loss or args.count_control:
                model.count_head = torch.nn.Linear(3*args.head_width+128,11)
            for module in model.modules():
                if isinstance(module, torch.nn.Dropout):
                    module.p = args.dropout
            dataset = TensorDataset(torch.from_numpy(images[train]), torch.from_numpy(g[train]), torch.from_numpy(y[train]))
            positive = y[train].sum(0)
            if args.balance_quality:
                sampling=quality_sampling_weights(y[train])
                sampler=WeightedRandomSampler(sampling,len(train),replacement=True,generator=torch.Generator().manual_seed(seed))
                loader=DataLoader(dataset,batch_size=64,sampler=sampler,generator=torch.Generator().manual_seed(seed))
                positive=(y[train]*sampling[:,None]).sum(0)/sampling.sum()*len(train)
            else:
                loader = DataLoader(dataset, batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(seed))
            pw = torch.from_numpy(np.sqrt((len(train)-positive)/np.maximum(positive, 1))).clamp(.75, 6)
            if args.positive_weight == 'none':
                pw = torch.ones_like(pw)
            criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pw,reduction='none')
            loss_weights = metric_label_weights(torch.from_numpy(y[train])) if args.metric_loss else torch.ones(y.shape[1])/y.shape[1]
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
            ema = make_ema(model,args.ema_decay)
            for _ in range(args.epochs):
                model.train()
                for x, geometry, target in loader:
                    x=select_training_views(x,args.train_views,view_generator)
                    if args.mixup_alpha:
                        weight = float(mix_rng.beta(args.mixup_alpha, args.mixup_alpha))
                        permutation = torch.randperm(len(target), generator=mix_generator)
                        x, geometry, target = mixup_features(x, geometry, target, weight, permutation)
                    optimizer.zero_grad(set_to_none=True)
                    if args.count_loss or args.count_control:
                        logits,count_logits=model(x,geometry,return_count=True)
                    else:logits=model(x,geometry)
                    elementwise = generalized_binary_loss(logits,target,pw) if args.robust_gce else criterion(logits,target)
                    if args.rdrop or args.two_pass_control:
                        second=model(x,geometry)
                        elementwise=.5*(elementwise+criterion(second,target))+args.rdrop*symmetric_bernoulli_kl(logits,second)
                    loss = (elementwise*loss_weights).sum(1).mean() if args.metric_loss else elementwise.mean()
                    if args.quality_bound_weight:
                        loss=loss+args.quality_bound_weight*quality_bound_penalty(logits)
                    if args.quality_rank_weight:
                        loss=loss+args.quality_rank_weight*quality_ranking_loss(logits[:,-1],target[:,-1])
                    if args.count_loss or args.count_control:
                        loss=loss+args.count_loss*torch.nn.functional.cross_entropy(count_logits,target[:,:-1].sum(1).long())
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Nonfinite screen loss')
                    loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5); optimizer.step()
                    if ema is not None:ema.update_parameters(model)
                scheduler.step()
            if ema is not None:model=ema.module
            model.eval()
            with torch.inference_mode():
                p = np.concatenate([model(torch.from_numpy(images[i:i+64]), torch.from_numpy(g[i:i+64])).sigmoid().numpy() for i in range(0, len(y), 64)])
            alpha, rule, thresholds, _ = optimize_quality_blend(y[cal], p[cal])
            pred = enforce_quality_consistency(p[screen], alpha, rule) >= thresholds
            metrics = competition_score(y[screen], pred)
            reference = predictions.get((seed, reference_name))
            record = {'variant': name, 'seed': seed, 'metrics': metrics,
                'missing_indicator_columns':missing_columns if args.missing_indicators else [],
                'spatial_columns':0 if spatial is None else spatial.shape[1],
                'spatial_slots':spatial_slots,
                'relation_columns':0 if relations is None else relations.shape[1],
                'seconds': time.monotonic()-run_start, 'active_features': sum(c in allowed for c in cleaner.columns)}
            if reference is not None:
                rng = np.random.default_rng(2026); delta = []
                for _ in range(200):
                    ix = rng.integers(0, len(screen), len(screen))
                    delta.append(competition_score(y[screen][ix], pred[ix])['score'] - competition_score(y[screen][ix], reference[ix])['score'])
                record['reference'] = reference_name
                record['delta_vs_reference'] = metrics['score'] - competition_score(y[screen], reference)['score']
                record['paired_bootstrap_95'] = np.quantile(delta, [.025, .975]).tolist()
            predictions[seed, name] = pred
            np.savez_compressed(out / f'{name}_{seed}.npz', probabilities=p, thresholds=thresholds, alpha=alpha, rule=rule)
            records.append(record)
            (out / 'results.json').write_text(json.dumps({'runs': records, 'elapsed_seconds': time.monotonic()-started}, indent=2))
            print(json.dumps(record), flush=True)
    print('FINISHED', out, flush=True)


if __name__ == '__main__':
    main()
