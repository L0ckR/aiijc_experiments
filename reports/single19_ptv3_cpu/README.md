# PTv3 bounded CPU feasibility: numerical GO, pretrained/GPU NO-GO

**GO для воспроизводимого bounded CPU input study; NO-GO для утверждения готового pretrained input contract, native encoder, fullcache или GPU.** Восемь original AIC train meshes, fold2,28,870–99,999faces,10,000 samples/mesh; labels2open/2intersection/5noisy с пересечениями. Использован тот же manifest, что в `reports/single19_pointsam_cpu/audit.json`, без нового label-based отбора. Все16 scale-policy/object combinations повторяемы побитово, original arrays неизменны, features конечны и normals единичны.

Время audit **3.344s**, process peak RSS **567.03MiB** с Torch runtime. Пять tests прошли. Ни сеть, ни checkpoint, ни GPU/Colab/jobs в этом шаге не использовались. GPU скрыт, `torch.cuda.is_initialized()` до/после false.

## Raw adapter и точное отличие от upstream

`surface_samples` повторно использует проверенный bounded raw face-normal sampler: uniform area sampling, исходный winding, no welding/repair, per-item deterministic seed. Лимит100k faces; invalid/all-degenerate inputs отвергаются. Original bbox center/extents сохранены. SurfaceXYZ сначала float32 в normalized coordinates, затем восстанавливается в raw units float64; grid transforms вычисляются в float64, final model coord/feat —float32. Это явный precision contract, не утверждение идентичности ScanNet input dtype.

Выполнены **сохранённые pinned `CenterShift`, `GridSample`, `NormalizeColor` classes**, без sparse model import. Точная `GridSample(mode='train',hash_type='fnv')` representative rule сохранена, но вместо global RNG ей предоставлен per-item local RandomState; global RNG не изменяется. Это намеренная детерминизация, не bitwise replay author's random draw. Upstream validation config тоже имеет mode=train; `.eval()` модели не делает этот preprocessing автоматически детерминированным.

Features —**RGB+normals**. Raw neutralRGB127.5 нормализуется в0; XYZ передаётся отдельно. Normals берутся от выбранных исходных faces и не усредняются при объединении в voxel. Стандартные `coord`, `feat`, `grid_coord`, `offset` сопровождаются original sample index/inverse map. No-color domain adaptation остаётся unvalidated для качества.

Два заранее обозначенных режима:

- **metric:** исходные единицы координат; author CenterShift и grid0.02.
- **bbox_unit:** sampled bbox центрируется и isotropically масштабируется до max extent2, затем те же CenterShift и grid0.02. Это experimental CAD adapter, не pretrained normalization equivalence.

Source/config/hash provenance проверены по предыдущему candidate decision: PTv3 detached code `3229e9b7de1770c8ad17c316f8e349982de509f8`; transform helper snapshot Pointcept `df36980119f4636beb2d02d04ef3b2fec0fddfba`. Snapshot caveat о невосстановленном exact encoder runtime остаётся в `reports/single19_ptv3_candidate/README.md`.

## 0.02 grid: измеренный domain impact

| Policy | Min–max surviving voxels | Mean retained sample fraction | Mean fraction input normals differing >15° from retained voxel normal |
|---|---:|---:|---:|
| Metric raw units | 1,816–10,000 | **43.849%** | **13.969%** |
| Bbox-unit | 5,511–8,673 | **72.824%** | **5.505%** |

Последний показатель измеряет потерю sampled normal variation при выборе одного представителя voxel, не label prediction. Retention — доля10k sample points, не доля площади mesh. Более высокий retention сам по себе не доказывает лучший classifier.

Семь объектов имеют max raw extent≈1, один≈172.357. У последнего metric grid сохраняет все10k points, bbox policy —8,594. У другого объекта те же policies дают1,816 и5,511. Поэтому raw0.02 нельзя считать универсальной семантически одинаковой настройкой для arbitrary organizer units. Все8 реальных cases укладываются в PTv3 serialization depth≤16; synthetic extent2000 при grid0.02 корректно помечается неподдерживаемым.

Thin/open fixture показывает конкретное ограничение: два раздельных sampled surface layers наz=.001/.009 при одинаковыхXY попадают в один0.02 voxel. Это не доказывает, что каждый реальный open дефект исчезает, но исключает гарантию сохранения тонких разрывов. Mesh arrays остаются нетронутыми; потеря происходит в encoder representation.

## Flash/non-Flash: что проверено

Pinned model вызывает **direct `flash_attn_varlen_qkvpacked_func`** или explicit matmul+softmax; обычный `sdpa_kernel` wrapper сам по себе не изменит upstream path. Default `shuffle_orders=True` вызывает `torch.randperm` при serialization без зависимости от `.training`; для дальнейшей повторяемости нужны item-seeded permutations либо явно фиксированные orders.

CPU FP32 controlled fixture, одинаковые q/k/v и weights:1024-token patch выдаёт0.5 во всех позициях,128-token patches —1 в первой половине/0 во второй; **max и mean absolute difference0.5**. Это доказательство **семантического эффекта смены patch/receptive field**, не утверждение, что сам FlashAttention отличается математически от exact attention.

При одинаковом patch128 manual attention и CPU Torch SDPA на seeded random fixture расходятся максимум на**3.8743e-7**. Actual Flash kernel, FP16/CUDA, PTv3 padding/inverse maps и sparse/full-model features не выполнялись. Поэтому ни CPU SDPA agreement, ни уменьшение patch не дают pretrained-native equivalence.

## Dependencies и analytic T4 budget

В текущем PyTorch2.14.0+cu130 отсутствуют **spconv, torch_scatter, flash_attn, addict**. Проверены module/distribution metadata, без installs/import native CUDA. Full-model parameter count46,179,272 взят из ранее сохранённого авторского log; **0.688GiB** —FP32 weights+grads+Adam baseline, не peak.

Batch1,≤10k active voxels, первый stage2heads: один FP32 dense attention tensor сpadding ≈**80MiB** приpatch1024, **9.875MiB** при128. Это не суммарная память14 encoder blocks; coarse voxel counts, sparse convolution indice maps/workspaces и backward activations здесь не измерены. Proposed future cap8GiB/free9GiB остаётся гипотезой. На T4 upstream Flash backend или non-Flash variant сначала нужно отдельно проверить; уменьшение patch требует явного согласованного experiment definition, не скрытого OOM fallback.

## Tests и вердикт

Пять tests: deterministic raw samples/features; retained original face normals/opposite winding; unchanged mesh bytes; global-RNG isolation; RGB0 and unit normals; thin-layer voxel merge; raw-scale vs bbox difference; serialization depth guard; invalid normal rejection; patch semantic divergence; same-patch CPU attention numerical agreement.

```bash
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python -m unittest discover -s tests -p 'test_single19_ptv3_cpu.py'
.venv/bin/python scripts/single19_ptv3_cpu_audit.py
```

Implementation: `src/single19_ptv3_cpu.py`; machine evidence `audit.json`; outcome `decision.json`.

**Numeric adapter/reference study GO. Full raw-pretrained contract NO-GO:** sampling/grid policy loses scale-dependent detail and remains an explicitly experimental domain choice; wider face-size support absent. **Native/pretrained/GPU NO-GO:** sparse dependencies, safe strict checkpoint loading, serialization/backend compatibility и actual T4 peak не проверены. Счёт качества не измерялся; >19 не утверждается.
