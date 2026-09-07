# Kandinsky-linked methods versus our standalone experiments

**Вывод: GO для ограниченной CPU feasibility одной новой ветки — TRELLIS SparseStructureEncoder. NO-GO для полного Kandinsky/TRELLIS генератора, автоматической загрузки весов и GPU gate сейчас.** Это новый pretrained3D-VAE признак, а не переименование закрытой реконструкции DINO. Статья описывает генерацию ассетов, не готовый конкурсный классификатор. [Статья SberDevices](https://habr.com/ru/companies/sberdevices/articles/908820/).

`exact tested` означает тот же механизм для классификатора; `equivalent` — проверенный ограниченный аналог, не идентичную генеративную систему; `untested` — соответствующего эксперимента не найдено; `irrelevant` — сам генеративный этап не выдаёт нужных11 меток.

| Метод | Статус | Фактическое сопоставление с reports |
|---|---|---|
| Pretrained3D VAE latent | **untested** | `single19_domain_*` реконструирует2D normal-map patches DINO-B; это не geometry VAE и не neural-field latent. Его−1.47 не закрывает предложенную ветку. |
| Hierarchical representation | **equivalent** лишь для локальной геометрической иерархии; **untested** для hierarchical VAE | DGCNN, centroid MeshNet и topology gate закрыты; OpenShape/PointNeXt — отдельные point-encoder линии. Ни одна не является voxel VAE TRELLIS. `single19_individual_registry_audit.md`, `single19_topology_gate/paired_audit.json`, `single19_pointnext_candidate.md`. |
| Unstructured vector-set representation | **untested** как pretrained3DShape2VecSet VAE | View-query attention и PointBERT похожи наличием токенов, но их входы/предобучение другие. Не считать их точным тестом latent neural fields. |
| Gaussian representation | **untested; irrelevant** как обязательный decoder | Gaussian-splatting encoder/representation gate не найден. Для11 меток не нужно генерировать/рендерить Gaussian ассет. |
| DiT / Flow Matching | **untested; irrelevant** как обязательный classifier component | Обычный ViT-head Transformer не является diffusion/flow denoiser. В reports нет flow-training классификатора. Добавление генерации из шума не даёт само по себе grounded quality scores. |
| DINOv2 conditioning | **exact tested** DINOv2 encoder для classifier; **untested/irrelevant** generative conditioning | B/L/G features и fine-tuning уже исследованы; DINOv2 allblocks fold0≈13.9547. Это не запуск генератора с DINO-conditioning. `dinov2_allblocks_final_comparison.json`, `single19_individual_registry_audit.md`. |
| Multi-view consistency | **equivalent** aggregation/context; **untested** exact geometry-aware view-consistency loss | Six-view class attention, pooling и cross-view Transformer проверены: context13.5372/13.7264 против13.7824/13.7605. R-Drop проверяет две dropout-реализации, не camera-correspondence consistency. `colab_context_results.json`, `siglip_rdrop_*/results.json`. |
| Separate geometry/texture stages | **equivalent** geometry/image feature branches; **irrelevant** staged asset generation | Geometry-only classifiers, joint geometry+visual heads, raw/shaded rendering сравнены; разделённый генератор geometry→PBR не является отдельным classifier. Раздельные quality/defect branches тоже другой механизм. `geometry_logloss.md`, `clip_shaded12_final_comparison.json`, `single19_visual_geo_gate/paired_audit.json`. |

Ни одно точное совпадение в таблице не подтверждает19; scores разных compact/fullfold протоколов нельзя смешивать. Использованы существующие отчёты, нового train/test/LB анализа здесь нет.

## Единственный выбранный encoder

Выбран **TRELLIS SparseStructureEncoder**, `microsoft/TRELLIS-image-large/ckpts/ss_enc_conv3d_16l8_fp16.safetensors`. Это первый geometry-occupancy VAE encoder, **не** SLAT encoder, не Gaussian decoder и не1.2B image-to-3D pipeline. Официальный README прямо относит MIT к моделям; карточка конкретного model repository также маркирована MIT. Рендереры с отдельными лицензиями в этот encoder не входят. [Лицензия моделей](https://github.com/microsoft/TRELLIS#%EF%B8%8F-license), [карточка checkpoint repository](https://huggingface.co/microsoft/TRELLIS-image-large).

HF revision `25e0d31ffbebe4b5a97464dd851910efc3002d96`; file119,068,016bytes; LFS SHA256 `107874eeaa0feb82f51b19db5da7db534fb7e7f19e5a122b9ff1bc2e258bfc6d`. Public/ungated API иHTTP206 prefix probe подтверждают доступность. Прочитаны только65,536bytes префикса, из них6440bytes JSON-заголовок; полный checkpoint не скачан. Header:74 tensors,59,298,192 elements, mixedF16/F32. [Файл на зафиксированной ревизии](https://huggingface.co/microsoft/TRELLIS-image-large/blob/25e0d31ffbebe4b5a97464dd851910efc3002d96/ckpts/ss_enc_conv3d_16l8_fp16.safetensors), [конфигурация](https://huggingface.co/microsoft/TRELLIS-image-large/blob/25e0d31ffbebe4b5a97464dd851910efc3002d96/ckpts/ss_enc_conv3d_16l8_fp16.json).

**Почему не3DShape2VecSet:** официальный репозиторий даёт ссылку на pretrained archive в GoogleDrive и MIT code badge, но одновременно содержит “for academic research use only”. Однозначная permissive-лицензия конкретных весов не подтверждена. Это не утверждение юридического запрета; это недостаточное основание пройти наш weight-license gate. Второй кандидат не выбран. [Официальный README](https://github.com/1zb/3DShape2VecSet).

## Вход, латент и T4

Официальный voxelizer использует triangle-surface voxels64³ в[-.5,.5] сшагом1/64; это не заполнение внутреннего объёма. Организаторские NPZ vertices/faces совместимы по типу данных, но нужно воспроизвести нормализацию bbox и границы. Редкие дырки/пересечения меньше voxel шага могут потеряться. Нельзя заменять triangle rasterization редкой выборкой10k точек или молча чинить/замыкать mesh. [Voxelizer](https://github.com/microsoft/TRELLIS/blob/442aa1e1afb9014e80681d3bf604e8d728a86ee7/dataset_toolkits/voxelize.py), [формирование occupancy tensor](https://github.com/microsoft/TRELLIS/blob/442aa1e1afb9014e80681d3bf604e8d728a86ee7/trellis/datasets/sparse_structure.py).

Dense Conv3d encoder:channels32/128/512,2 residual blocks науровень,2 middleblocks,latent8channels. На64³ получается8×16³; `sample_posterior=False` возвращает детерминированное mean. У выбранного encoder нет DINO, diffusion, Gaussian renderer, spconv или attention/FlashAttention. Нужно изолировать только его исходник и простые norm/spatial/utils helpers, не устанавливать полный TRELLIS rendering stack. [Encoder source](https://github.com/microsoft/TRELLIS/blob/442aa1e1afb9014e80681d3bf604e8d728a86ee7/trellis/models/sparse_structure_vae.py).

Оценка по metadata: файл113.55MiB; консервативныеFP32 weights+grads+Adam≈.884GiB; один32-channel64³FP16 activation16MiB. Это делает isolatedbatch1 наT4 правдоподобным, **не измеренным**. CuDNN workspaces, сохранённые activations и runtime dependencies ещё не проверены. Предлагаемый future smoke:cap3.5GiB/free4.5GiB, строгийstop при превышении. Требование≥16GB полного upstream pipeline не является замером выбранного encoder и не переносится на него автоматически.

## Конкретный go/no-go

**GO только к CPU preprocessing/encoder feasibility:**32 original-train meshes, deterministic triangle voxels, проверить unit cube, boundary cases, thin/open fixtures, finite occupancy, стоимость/RSS и неизменность исходной topology. Затем отдельно разрешённые119MB веса:strict74tensor matching и forward posterior mean, безdecoder. Если preprocessingнеэквивалентен либо тонкие дефекты систематически стираются, **NO-GO без fullcache/GPU**.

Лишь после этого возможен новый bounded standalone gate: один geometrylatent classifier+6rawgeometryscalars; exact1553/500/1021,2seeds,train-only scaler,cal-only thresholds, paired metric/AP. Никакого label cleaning, скрытого восстановления “идеального”mesh или ensemble. Геометрическое VAE-предобучение — новая причинная гипотеза, но не доказанный резерв19. GPU/Colab/lease, скачивание полногоcheckpoint и обучение в этом аудите не выполнялись.

Metadata,74tensorheader, encoder config и SHA исходников сохранены рядом; решение в `candidate.json`.
