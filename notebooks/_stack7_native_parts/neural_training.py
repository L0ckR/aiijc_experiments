"""Direct neural preprocessing, training and inference for visible notebook cells."""


def native_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def native_file_sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def native_json_write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def download_neural_backbones(output_dir):
    weights = {}
    for source, recipe in NEURAL_RECIPES.items():
        path = hf_hub_download(
            repo_id='timm/' + recipe['backbone'], filename='model.safetensors',
            revision=recipe['pretrained_revision'], cache_dir=str(Path(output_dir)/'public_weights'))
        if native_file_sha(path) != recipe['pretrained_sha256']:
            raise ValueError('Public pretrained checkpoint checksum mismatch: ' + source)
        weights[source] = str(path)
        print(source, 'public weights verified', flush=True)
    return weights


def native_load_backbone(backbone, source, weights):
    recipe = NEURAL_RECIPES[source]
    if native_file_sha(weights[source]) != recipe['pretrained_sha256']:
        raise ValueError('Pretrained checkpoint changed')
    state = load_file(weights[source], device='cpu')
    if recipe['kind'] == 'convnext':
        state = {k: v for k, v in state.items() if k not in ('head.fc.weight', 'head.fc.bias')}
    if recipe['backbone'].startswith('vit_base_patch14_dinov2'):
        from timm.models.vision_transformer import checkpoint_filter_fn
        state = checkpoint_filter_fn(state, backbone)
    backbone.load_state_dict(state, strict=True)


def native_image_transform(source, train=False):
    recipe = NEURAL_RECIPES[source]
    size = recipe['image_size']
    if recipe['kind'] == 'partial_vit':
        mean, std = ((.5,)*3, (.5,)*3) if source == 'siglip_current' else (IMAGENET_MEAN, IMAGENET_STD)
        return v2.Compose([v2.ToImage(), v2.Resize((size, size), interpolation=InterpolationMode.BICUBIC,
                           antialias=True), v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean, std)])
    transforms = [v2.ToImage(), v2.Resize((size, size), antialias=True)]
    if train:
        transforms.append(RandomNormalMapHorizontalFlip())
    return v2.Compose(transforms + [v2.ToDtype(torch.float32, scale=True),
                                  v2.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


class NativeSixViewDataset(Dataset):
    def __init__(self, ids, image_index, geometry, source, labels=None, train=False):
        self.ids = list(ids)
        self.image_index = image_index
        self.geometry = np.asarray(geometry, dtype=np.float32)
        self.labels = None if labels is None else np.asarray(labels, dtype=np.float32)
        self.transform = native_image_transform(source, train=train)
        if len(self.ids) != len(set(self.ids)) or len(self.ids) != len(self.geometry):
            raise ValueError('Dataset ID/geometry mismatch')
        if not np.isfinite(self.geometry).all():
            raise ValueError('Nonfinite geometry after fit-only preprocessing')
        if any(i not in image_index or not Path(image_index[i]).is_file() for i in self.ids):
            raise FileNotFoundError('Missing requested PNG')
        if self.labels is not None and self.labels.shape != (len(self.ids), 11):
            raise ValueError('Invalid training label shape')

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        item_id = self.ids[index]
        with Image.open(self.image_index[item_id]) as image:
            views = torch.stack([self.transform(view.convert('RGB')) for view in split_six_views(image)])
        result = {'images': views, 'geometry': torch.from_numpy(self.geometry[index]), 'item_id': item_id}
        if self.labels is not None:
            result['target'] = torch.from_numpy(self.labels[index])
        return result


def native_loader(dataset, batch_size, shuffle=False, seed=42, workers=2):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                      pin_memory=True, persistent_workers=workers > 0,
                      generator=torch.Generator().manual_seed(seed))


class NativeDinoStatNet(nn.Module):
    def __init__(self, geometry_dim, source):
        super().__init__()
        recipe = NEURAL_RECIPES[source]
        self.backbone = timm.create_model(recipe['backbone'], pretrained=False,
                                          num_classes=0, img_size=recipe['image_size'])
        self.head = FrozenViewHead(2*self.backbone.num_features, geometry_dim)
        self.backbone.requires_grad_(False)
        for block in self.backbone.blocks[-4:]:
            block.requires_grad_(True)
        self.backbone.norm.requires_grad_(True)

    def forward(self, images, geometry):
        batch, views = images.shape[:2]
        with torch.amp.autocast('cuda', enabled=images.is_cuda):
            tokens = self.backbone.forward_features(images.flatten(0, 1))
            prefix = self.backbone.num_prefix_tokens
            pooled = tokens[:, 0] if prefix else self.backbone.forward_head(tokens, pre_logits=True)
            descriptors = torch.cat([pooled, tokens[:, prefix:].mean(1)], 1)
        descriptors = descriptors.to(torch.float16).float().reshape(batch, views, -1)
        return self.head(descriptors, geometry.float())


@torch.inference_mode()
def extract_native_descriptors(source, data, weights, output_dir, workers=2):
    if source not in ('siglip_current', 'dino_current'):
        raise ValueError('Only the two frozen visual descriptor sources are used')
    if not torch.cuda.is_available():
        raise RuntimeError('Select a GPU runtime')
    recipe = NEURAL_RECIPES[source]
    root = Path(output_dir)/'descriptors'/source
    root.mkdir(parents=True, exist_ok=True)
    ids = sorted(data['train_ids']) + sorted(data['test_ids'])
    identity = {'source': source, 'recipe': recipe, 'ids': ids,
                'images': {i: native_file_sha(data['image_index'][i]) for i in ids}}
    manifest_path, array_path = root/'manifest.json', root/'views.npy'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest['identity'] != identity:
            raise ValueError('Descriptor input/recipe changed; use a fresh output directory')
        if manifest.get('status') == 'completed':
            if native_file_sha(array_path) != manifest['array_sha256']:
                raise ValueError('Completed descriptor array changed')
            array = np.load(array_path, mmap_mode='r')
            return {'ids': ids, 'path': array_path, 'shape': list(array.shape)}
    # Match the original standalone frozen-cache extraction numerical mode.
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False
    model = timm.create_model(recipe['backbone'], pretrained=False, num_classes=0, img_size=recipe['image_size'])
    native_load_backbone(model, source, weights)
    model = model.cuda().eval()
    shape = (len(ids), 6, 2*model.num_features)
    native_json_write(manifest_path, {'status': 'running', 'identity': identity})
    # An interrupted extraction restarts this source; completed sources are reused.
    array = np.lib.format.open_memmap(array_path, mode='w+', dtype=np.float16, shape=shape)
    ds = NativeSixViewDataset(ids, data['image_index'], np.zeros((len(ids), 1), np.float32), source)
    batches = native_loader(ds, batch_size=1, workers=workers)
    offset = 0
    for batch in batches:
        images = batch['images'].cuda()
        with torch.amp.autocast('cuda'):
            tokens = model.forward_features(images.flatten(0, 1))
            prefix = model.num_prefix_tokens
            pooled = tokens[:, 0] if prefix else model.forward_head(tokens, pre_logits=True)
            descriptors = torch.cat([pooled, tokens[:, prefix:].mean(1)], 1)
        if not torch.isfinite(descriptors).all():
            raise FloatingPointError('Nonfinite frozen descriptors')
        array[offset:offset+len(images)] = descriptors.reshape(len(images), 6, -1).float().cpu().numpy()
        offset += len(images)
        if offset % 250 == 0:
            print(source, 'descriptors', offset, '/', len(ids), flush=True)
    array.flush()
    del array, model, batches, ds
    gc.collect()
    torch.cuda.empty_cache()
    native_json_write(manifest_path, {'status': 'completed', 'identity': identity,
                                     'array_sha256': native_file_sha(array_path), 'shape': list(shape)})
    return {'ids': ids, 'path': array_path, 'shape': list(shape)}


def native_geometry_for_fit(tables, source, fit_ids, predict_ids):
    if set(fit_ids) & set(predict_ids):
        raise ValueError('Training and prediction IDs overlap')
    raw = NEURAL_RECIPES[source]['geometry'] == 'raw87_zero_fill'
    frame = pd.concat([tables['raw_train'], tables['raw_test']]) if raw else pd.concat([tables['train'], tables['test']])
    if not frame.index.is_unique:
        raise ValueError('Duplicate geometry IDs')
    frame = frame.loc[list(fit_ids)+list(predict_ids)].copy()
    if raw:
        frame = frame.replace([np.inf, -np.inf], 0).fillna(0).astype(np.float32)
        columns, dropped = frame.columns.tolist(), {}
        median = np.zeros(len(columns), dtype=np.float32)
    else:
        cleaner = stack7_native_FeatureCleaner().fit(frame.loc[fit_ids])
        frame = cleaner.transform(frame)
        columns, dropped = cleaner.columns, cleaner.dropped
        median = frame.loc[fit_ids].median().fillna(0).to_numpy()
        frame = frame.fillna(pd.Series(median, index=columns)).astype(np.float32)
    values = frame.to_numpy(np.float32)
    mean = values[:len(fit_ids)].mean(0)
    std = values[:len(fit_ids)].std(0).clip(1e-6)
    values = (values - mean)/std
    if not raw:
        values = np.clip(values, -10, 10)
    if not np.isfinite(values).all():
        raise ValueError('Invalid geometry after fit-only scaling')
    return values, {'columns': columns, 'dropped': dropped, 'median': median,
                    'mean': mean, 'std': std, 'fit_ids': list(fit_ids)}


class NativeFrozenDescriptorDataset(Dataset):
    """Read one object's six FP16 descriptors on demand; never copy the full cache."""

    def __init__(self, descriptor, geometry, labels, fit_ids):
        self.path = str(descriptor['path'])
        ids = list(map(str, descriptor['ids']))
        fit_ids = list(map(str, fit_ids))
        if len(ids) != len(set(ids)) or len(fit_ids) != len(set(fit_ids)):
            raise ValueError('Duplicate descriptor or fit IDs')
        positions = {item_id: index for index, item_id in enumerate(ids)}
        if not set(fit_ids).issubset(positions):
            raise ValueError('Frozen descriptors do not cover all fit IDs')
        self.positions = np.asarray([positions[item_id] for item_id in fit_ids], dtype=np.int64)
        self.geometry = np.asarray(geometry, dtype=np.float32)
        self.labels = np.asarray(labels, dtype=np.float32)
        if self.geometry.ndim != 2 or len(self.geometry) != len(fit_ids):
            raise ValueError('Frozen descriptor geometry row mismatch')
        if self.labels.shape != (len(fit_ids), 11):
            raise ValueError('Frozen descriptor target shape mismatch')
        if not np.isfinite(self.geometry).all() or not np.isfinite(self.labels).all():
            raise ValueError('Nonfinite geometry or labels')
        cache = np.load(self.path, mmap_mode='r', allow_pickle=False)
        if cache.ndim != 3 or cache.shape[:2] != (len(ids), 6) or cache.dtype != np.float16:
            raise ValueError('Expected an aligned N x 6 x D FP16 descriptor file')
        self.feature_dim = cache.shape[2]
        self.shape = cache.shape
        del cache
        self._cache = None

    def __len__(self):
        return len(self.positions)

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_cache'] = None  # Workers open their own read-only mapping.
        return state

    def __getitem__(self, index):
        if self._cache is None:
            self._cache = np.load(self.path, mmap_mode='r', allow_pickle=False)
            if self._cache.shape != self.shape or self._cache.dtype != np.float16:
                raise ValueError('Descriptor file changed after Dataset initialization')
        views = np.array(self._cache[int(self.positions[index])], dtype=np.float32, copy=True)
        if not np.isfinite(views).all():
            raise ValueError('Nonfinite frozen descriptor row')
        return (torch.from_numpy(views),
                torch.from_numpy(self.geometry[index].copy()),
                torch.from_numpy(self.labels[index].copy()))


def native_warm_head(source, descriptor, geometry, labels, fit_ids, seed, record):
    recipe = NEURAL_RECIPES[source]
    dataset = NativeFrozenDescriptorDataset(descriptor, geometry, labels, fit_ids)
    model = FrozenViewHead(dataset.feature_dim, geometry.shape[1]).cuda()
    # Keep the original batch size, single-process loader and generator order.
    batches = DataLoader(dataset,
                         batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=recipe['warm_epochs'])
    positive = torch.from_numpy(labels).sum(0)
    weights = ((len(labels)-positive)/positive.clamp_min(1)).sqrt().clamp(.75, 6).cuda()
    criterion = nn.BCEWithLogitsLoss(pos_weight=weights)
    for epoch in range(recipe['warm_epochs']):
        model.train()
        total = 0.
        for a, g, target in batches:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(a.cuda(), g.cuda()), target.cuda())
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite warm-head loss')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            total += loss.item()
        scheduler.step()
        record('warm', epoch+1, total/len(batches))
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}


def native_accumulation_divisor(kind, step, steps, accumulation):
    # Preserve the leader's historical short ConvNeXt window weighting.
    if kind == 'convnext':
        return accumulation
    return min(accumulation, steps-(step//accumulation)*accumulation)


def native_train_image_epochs(model, batches, labels, recipe, groups, record):
    optimizer = torch.optim.AdamW(groups, weight_decay=recipe['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=recipe['epochs'])
    positive = torch.from_numpy(labels).sum(0)
    weights = ((len(labels)-positive)/positive.clamp_min(1)).sqrt().clamp(.75, 6).cuda()
    criterion = nn.BCEWithLogitsLoss(pos_weight=weights)
    scaler = torch.amp.GradScaler('cuda', init_scale=recipe['grad_scale'])
    successful, skipped = 0, 0
    for epoch in range(recipe['epochs']):
        model.train()
        if recipe['kind'] == 'partial_vit':
            model.backbone.eval()
        optimizer.zero_grad(set_to_none=True)
        total = 0.
        for step, batch in enumerate(batches):
            images, geometry, target = (batch[k].cuda() for k in ('images', 'geometry', 'target'))
            with torch.amp.autocast('cuda', enabled=recipe['kind'] == 'convnext'):
                loss = criterion(model(images, geometry), target)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite image loss')
            divisor = native_accumulation_divisor(recipe['kind'], step, len(batches), recipe['accumulation'])
            scaler.scale(loss/divisor).backward()
            total += loss.item()
            if (step+1) % recipe['accumulation'] == 0 or step+1 == len(batches):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 5)
                before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() < before:
                    skipped += 1
                else:
                    successful += 1
                optimizer.zero_grad(set_to_none=True)
            if (step+1) % 100 == 0:
                record('image_batches', epoch+1, total/(step+1))
        if successful == 0:
            raise RuntimeError('No successful optimizer update')
        scheduler.step()
        record('image', epoch+1, total/len(batches))
    return {'successful_optimizer_updates': successful, 'skipped_optimizer_updates': skipped}


@torch.inference_mode()
def native_image_inference(model, batches, source):
    model.eval()
    parts = []
    for batch in batches:
        images, geometry = batch['images'].cuda(), batch['geometry'].cuda()
        # ConvNeXt inference is FP32; the ViT forward owns its internal autocast.
        logits = model(images, geometry)
        if NEURAL_RECIPES[source]['tta'] == 'legacy':
            reflected = images.flip(-1).clone()
            reflected[:, :, 0] = (1-2*IMAGENET_MEAN[0])/IMAGENET_STD[0] - reflected[:, :, 0]
            logits = (logits + model(reflected, geometry))/2
        parts.append(logits.sigmoid().float().cpu().numpy())
    probability = np.concatenate(parts)
    if not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
        raise ValueError('Invalid image probabilities')
    return probability


def fit_neural_source(source, tables, train_labels, image_index, descriptors, weights,
                      fit_ids, predict_ids, seed, model_dir, workers=2):
    if not torch.cuda.is_available():
        raise RuntimeError('Select a GPU runtime')
    recipe = NEURAL_RECIPES[source]
    native_seed(seed)
    torch.set_num_threads(2)
    labels = train_labels.loc[fit_ids, TARGET_COLUMNS].to_numpy(np.float32)
    geometry, preprocessing = native_geometry_for_fit(tables, source, fit_ids, predict_ids)
    root = Path(model_dir)
    root.mkdir(parents=True, exist_ok=True)
    history = []
    def record(stage, epoch, loss):
        row = {'stage': stage, 'epoch': epoch, 'loss': float(loss)}
        history.append(row)
        native_json_write(root/'history.json', history)
        print(source, row, flush=True)
    if recipe['kind'] == 'partial_vit':
        head = native_warm_head(source, descriptors[source], geometry[:len(fit_ids)], labels, fit_ids, seed, record)
        native_seed(seed)  # The historical fine-tune starts with a fresh RNG state.
        model = NativeDinoStatNet(geometry.shape[1], source).cuda()
        native_load_backbone(model.backbone, source, weights)
        model.head.load_state_dict(head)
        del head
        groups = [{'params': [p for p in model.backbone.parameters() if p.requires_grad], 'lr': 1e-5},
                  {'params': model.head.parameters(), 'lr': 5e-5}]
    else:
        model = MultiViewNet(geometry.shape[1], 11, recipe['backbone'], pretrained=False).to('cuda', memory_format=torch.channels_last)
        native_load_backbone(model.backbone, source, weights)
        groups = [{'params': model.backbone.parameters(), 'lr': recipe['lr']*.2},
                  {'params': [p for n, p in model.named_parameters() if not n.startswith('backbone.')], 'lr': recipe['lr']}]
    train_ds = NativeSixViewDataset(fit_ids, image_index, geometry[:len(fit_ids)], source, labels, train=True)
    predict_ds = NativeSixViewDataset(predict_ids, image_index, geometry[len(fit_ids):], source)
    batches = native_loader(train_ds, recipe['batch_size'], shuffle=True, seed=seed, workers=workers)
    evaluation = native_loader(predict_ds, recipe['batch_size'], seed=seed, workers=workers)
    audit = native_train_image_epochs(model, batches, labels, recipe, groups, record)
    # Release training workers and their buffers before starting inference workers.
    del batches, train_ds
    gc.collect()
    probability = native_image_inference(model, evaluation, source)
    if recipe['kind'] == 'partial_vit':
        names = {n for n, p in model.named_parameters() if p.requires_grad}
        state = {k: v.detach().cpu() for k, v in model.state_dict().items() if k in names}
        state_kind = 'trainable_delta'
    else:
        state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        state_kind = 'full'
    torch.save({'model': state, 'state_kind': state_kind, 'source': source, 'recipe': recipe,
                'preprocessing': preprocessing, 'fit_ids': list(fit_ids), 'predict_ids': list(predict_ids),
                'seed': seed, 'targets': TARGET_COLUMNS, 'audit': audit}, root/'model.pt')
    del model, state, evaluation, groups, predict_ds
    gc.collect()
    torch.cuda.empty_cache()
    return probability


def replay_neural_source(checkpoint, image_index, weights, tables, predict_ids, workers=2):
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    source, recipe = saved['source'], saved['recipe']
    if recipe != NEURAL_RECIPES[source] or saved['targets'] != TARGET_COLUMNS:
        raise ValueError('Saved neural recipe/target mismatch')
    pp = saved['preprocessing']
    raw = recipe['geometry'] == 'raw87_zero_fill'
    frame = pd.concat([tables['raw_train'], tables['raw_test']]) if raw else pd.concat([tables['train'], tables['test']])
    frame = frame.loc[predict_ids, pp['columns']].replace([np.inf, -np.inf], 0 if raw else np.nan)
    values = frame.fillna(pd.Series(pp['median'], index=pp['columns'])).to_numpy(np.float32)
    values = (values-pp['mean'])/pp['std']
    if not raw:
        values = np.clip(values, -10, 10)
    native_seed(saved['seed'])
    if recipe['kind'] == 'partial_vit':
        model = NativeDinoStatNet(values.shape[1], source).cuda()
        native_load_backbone(model.backbone, source, weights)
        missing, unexpected = model.load_state_dict(saved['model'], strict=False)
        expected = {n for n, p in model.named_parameters() if p.requires_grad}
        if unexpected or expected & set(missing):
            raise ValueError('Incomplete saved trainable delta')
    else:
        model = MultiViewNet(values.shape[1], 11, recipe['backbone'], pretrained=False).to('cuda', memory_format=torch.channels_last)
        model.load_state_dict(saved['model'], strict=True)
    ds = NativeSixViewDataset(predict_ids, image_index, values, source)
    batches = native_loader(ds, recipe['batch_size'], seed=saved['seed'], workers=workers)
    probability = native_image_inference(model, batches, source)
    del model, batches, ds, saved
    gc.collect()
    torch.cuda.empty_cache()
    return probability
