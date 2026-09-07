# Следующий независимый кандидат: PTv3 ScanNet200

**Выбран `Pointcept/PointTransformerV3`, `scannet200-semseg-pt-v3m1-0-base/model/model_best.pth`: GO по лицензии/доступности и к bounded source-input feasibility; NO-GO к pretrained/GPU execution сейчас.** Это supervised ScanNet200-pretrained 3D backbone для переноса на наши метки. Он не происходит от Uni3D/EVA/OpenShape, не PointNeXt и не geometry VAE. **Это не Sonata**: у выбранного более раннего supervised checkpoint собственная авторская MIT-карточка; NC-веса Sonata не используются.

## Почему заслуживает отдельной проверки

PTv3 объединяет sparse convolutions, сериализацию пространственных точек и иерархический attention. В отличие от фиксированных point-patch ViT, соседства и downsampling следуют пространственной сетке; опубликованный checkpoint адаптирован к200 indoor semantic classes. Потенциально это сохраняет локальную геометрию и multi-scale evidence для quality/noisy/lowpoly. Это **исследовательская гипотеза**, не подтверждённое улучшение >19. Indoor-scene pretraining отличается от одиночных CAD meshes; voxel quantization может стирать мелкие отверстия/пересечения. Connectivity из surface points не восстанавливается.

В локальных отчётах не найдено PTv3 supervised checkpoint extraction/training. Отказ от Sonata по NC-лицензии не является измеренным отрицательным результатом этого конкретного MIT checkpoint. Смысл кандидата — новая pretrained geometry hierarchy, а не повтор pipeline или заимствование улучшений опубликованного segmentation benchmark. [Официальная архитектура](https://github.com/Pointcept/PointTransformerV3/blob/3229e9b7de1770c8ad17c316f8e349982de509f8/model.py), [статья](https://arxiv.org/abs/2312.10035).

## Лицензия и происхождение

Официальный GitHub непосредственно ведёт к авторскому HF model zoo. Code MIT и **weight repository MIT** проверены отдельно; у exact ScanNet200 experiment указано no additional data. Это относится к выпущенному trained-from-scratch segmentation checkpoint, который является pretrained при переносе к нашей задаче. ScanNet200 benchmark mIoU35.3 не переводится в наш metric. [GitHub LICENSE](https://github.com/Pointcept/PointTransformerV3/blob/3229e9b7de1770c8ad17c316f8e349982de509f8/LICENSE), [HF card](https://huggingface.co/Pointcept/PointTransformerV3/blob/5e25cfaf759289b03db1f90f143b3dc5172929d3/README.md).

| Evidence | Pin |
|---|---|
| Detached source commit | `3229e9b7de1770c8ad17c316f8e349982de509f8` |
| HF revision | `5e25cfaf759289b03db1f90f143b3dc5172929d3` |
| File | `scannet200-semseg-pt-v3m1-0-base/model/model_best.pth` |
| Exact size | **554,758,440 bytes** |
| LFS SHA256 | `426355a950a4c86abdd191a464bc3598241a23601fde17b42f08d536a08fab88` |
| Availability | public/ungated API; checkpoint HEAD200, matching Content-Length |
| Checkpoint bytes downloaded | **0** |

Скачаны только code/config/card/API metadata и первые65,536 bytes **текстового training log**, а не checkpoint. Training log на строке385 сообщает **46,179,272 parameters полного segmentation model**. Это авторское измерение, не локальный state-dict count. Full SHA, pickle state schema, encoder-only parameter count и strict load не проверены. [Точный checkpoint](https://huggingface.co/Pointcept/PointTransformerV3/blob/5e25cfaf759289b03db1f90f143b3dc5172929d3/scannet200-semseg-pt-v3m1-0-base/model/model_best.pth), [training log](https://huggingface.co/Pointcept/PointTransformerV3/blob/5e25cfaf759289b03db1f90f143b3dc5172929d3/scannet200-semseg-pt-v3m1-0-base/train.log).

## Вход и standalone component

Сохранённый experiment config задаёт **6-channel features RGB+normal**, а координаты идут отдельно. Input dictionary содержит `coord`, `feat`, `grid_coord` или `grid_size`, `offset` или `batch`. Eval transforms: CenterShift, GridSample grid_size0.02, NormalizeColor с преобразованиемRGB/127.5−1. Это **метрический indoor grid**, а не готовая нормализация arbitrary CAD scale. Neutral rawRGB127.5→0 можно предложить для colorless NPZ; face normals должны оставаться raw winding. Нельзя заменять весь6D input наXYZ+RGB.

Encoder stages: channels32/64/128/256/512, depths2/2/2/6/2, heads2/4/8/16/32, strides2/2/2/2, four serialization orders z/z-trans/hilbert/hilbert-trans. Default attention patches1024; source поддерживает `cls_mode=True`, который оставляет encoder и исключает decoder. Выход — variable number of512D coarse tokens с batch grouping, а не готовый11-logit classifier. Segmentation config имеет decoder channels64/64/128/256 и200-class head: их исключение должно быть явным encoder-only state selection со строгой проверкой выбранных keys. [Exact experiment config](https://huggingface.co/Pointcept/PointTransformerV3/blob/5e25cfaf759289b03db1f90f143b3dc5172929d3/scannet200-semseg-pt-v3m1-0-base/config.py), [forward/cls_mode](https://github.com/Pointcept/PointTransformerV3/blob/3229e9b7de1770c8ad17c316f8e349982de509f8/model.py).

Для будущего raw-input audit нужен заранее фиксированный adapter: сохранить mesh без repair/welding, bounded uniform surface points с face normals, явный voxel-scale policy и raw center/extents side features, deterministic representative selection внутри voxel и фиксированные serialization orders. Нельзя считать CAD→unit box→0.02 grid точным pretrained replay. Проверить до model work количество оставшихся voxels, исчезающие thin/open fixtures, noisy normals и scale sensitivity. Такой adapter здесь **не реализован и не измерен**.

Source snapshot caveat: PointTransformerV3 repository закрепляет старый Pointcept submodule `df36980119f4636beb2d02d04ef3b2fec0fddfba`; ожидаемый отдельный PTv3 module path там возвращает404. Detached `model.py` доступен и сохранён. Helper transforms из старого pinned Pointcept сохранены, но полный exact checkpoint runtime ещё не восстановлен. Нельзя выдавать случайный latest Pointcept за environment исходного training record.

## T4 feasibility и точный attention blocker

По авторскому full-model count нижние оценки storage: **0.172GiB FP32 /0.086GiB FP16**; FP32 weights+gradients+Adam moments **0.688GiB**. Для encoder-only эти parameter суммы не больше full-model baseline, но sparse workspaces и сохранённые activations не входят в оценку. Размер554MB checkpoint не равен памяти одной model state.

Original config использует `enable_flash=True`, то есть прямой `flash_attn_varlen_qkvpacked_func`, **не PyTorch SDPA**. FlashAttention2 не заявляет поддержку T4 в основном CUDA backend; отдельный Turing fork существует, но PTv3 его ABI/numerics здесь не проверял. Просто обернуть модель в `sdpa_kernel` ничего не изменит. [Attention source](https://github.com/Pointcept/PointTransformerV3/blob/3229e9b7de1770c8ad17c316f8e349982de509f8/model.py), [FlashAttention support](https://github.com/Dao-AILab/flash-attention#nvidia-cuda-support).

Авторы допускают `enable_flash=False` и рекомендуют уменьшить patches до128. Non-Flash branch явно материализует patch-local attention; это работает без Flash extension, но changing1024→128 меняет receptive field. Для batch1 и10k surviving voxels первый stage(heads2) имеет один FP32 scores tensor примерно**80MiB** при patch1024, **9.875MiB** при128, с padding; это не сумма всех14 encoder blocks и не GPU peak. Более глубокие stage counts определяются spatial pooling, заранее неизвестны. Existing serialization padding/order при смене backend тоже требует проверки. Не заявлять эквивалентность до numerics comparison.

Локально отсутствуют `spconv`, `torch_scatter`, `flash_attn`, `addict`; проверены только module/distribution metadata, без установки или GPU initialization. SparseConv backend, spatial sorting/scatter, `.pth` loader и mixed precision всё ещё blockers. Возможный future bounded smoke —≤10k active voxels, batch1, cap8GiB/free9GiB, FP16+GradScaler, **заранее объявленный** non-Flash variant или проверенный compatible backend. OOM не разрешает незаметно уменьшать grid/patch/input. Реальный T4 runtime/peak **не измерен**.

## Решение и граница следующего шага

**Source/license/availability GO. Bounded CPU preprocessing/backend compatibility research GO. Immediate pretrained/GPU/fullcache NO-GO.** Следующие независимые доказательства: defect-preserving voxel-scale contract на32 raw train meshes; exact encoder state/schema и safe weights-only load; совместимый sparse runtime; deterministic serialization; Flash/non-Flash adaptation semantics; измеренный T4 peak после отдельной resource-проверки. Лишь затем имеет смысл standalone11-label classifier.

Это полезный дополнительный механизм после Point-SAM, но более низкий execution priority: хороший license grant не компенсирует scene-domain shift и sparse-runtime integration. Нет измеренного основания утверждать, что он приблизит >19. Нет large downloads, checkpoint deserialization, GPU, Colab или изменений активных jobs.
