# Следующий кандидат после TripoSG: Point-SAM ViT-L point encoder

**GO к source/CPU feasibility, NO-GO к GPU execution сейчас.** Выбран `yuchen0187/Point-SAM`, только `pc_encoder`, отдельный от image SAM и генеративных VAE. Локальных Point-SAM feature cache или supervised результатов не найдено. Это следующий исследовательский кандидат, не обещание >19 local и не основание вытеснить уже подготовленные/активные jobs.

## Причина выбора и независимость

Point-SAM обучает promptable **3D point-cloud segmentation**, используя object/part annotations и SAM-derived pseudo labels. Плотные patch embeddings могут сохранять границы частей и локальную неоднородность, которую семантическое global pooling подавляет. Это мотивирует проверку quality/lowpoly/noisy, но полезность для11 organizer labels не измерена. Point sampling всё равно не передаёт triangle connectivity и не гарантирует обнаружение open/intersection. [Проект авторов](https://point-sam.github.io/), [статья](https://arxiv.org/abs/2406.17741).

Standalone означает один обучаемый point encoder и один11-logit head. Prompt/mask decoders, внешние image/text модели и ensemble не нужны. Архитектура использует Uni3D-derived grouping/EVA-L, а training config прямо указывает Uni3D-L initialization. Поэтому **это не независимое происхождение backbone**, но отдельный опубликованный checkpoint после segmentation adaptation, ещё не проверенный в нашем проекте; он не повторяет OpenShape frozen fusion и не является 2D SAM-B. [Training config](https://github.com/zyc00/Point-SAM/blob/25f4fd9675479f3c951e830771595855ff7ed466/configs/large.yaml), [encoder source](https://github.com/zyc00/Point-SAM/blob/25f4fd9675479f3c951e830771595855ff7ed466/pc_sam/model/pc_encoder.py).

## Лицензия и доступные веса

Официальный GitHub README **напрямую ссылается** на `yuchen0187/Point-SAM` как pretrained ViT-L checkpoint. В карточке этого точного repository явно указан **Apache-2.0**; код имеет **MIT** (copyright BAAI-Vision, сохранённый авторами). Это авторский downstream grant, не предположение о лицензии исходного Uni3D checkpoint и не чужой mirror. Для практического пакета нужно сохранить обе лицензии и notices; allowlist проекта этим аудитом не менялась. [Прямая ссылка авторов](https://github.com/zyc00/Point-SAM/blob/25f4fd9675479f3c951e830771595855ff7ed466/README.md), [weight card](https://huggingface.co/yuchen0187/Point-SAM/blob/fb2cd5cd8047e3681491d82fc41b880a9a914fc8/README.md), [MIT source](https://github.com/zyc00/Point-SAM/blob/25f4fd9675479f3c951e830771595855ff7ed466/LICENSE).

| Pin | Значение |
|---|---|
| Code commit | `25f4fd9675479f3c951e830771595855ff7ed466` |
| HF revision | `fb2cd5cd8047e3681491d82fc41b880a9a914fc8` |
| Checkpoint | `model.safetensors` |
| File size | 1,244,245,632 bytes |
| LFS SHA256 | `bfe0aa4fee2d3c08251271e597954e6a2d26209d003c724d0ff049f578410ab2` |
| Bounded probe | HTTP206, bytes0–131071; прочитано131,072 bytes |
| JSON header | 74,696 bytes; полный header сохранён |

API подтверждает public/ungated доступность. Полный файл не скачан; полный SHA локально не проверен. Header содержит все F32 tensors: полный model311,042,732 elements; **pc_encoder484 tensors /306,413,480 elements**. В encoder входят также сохранённые timm visual/head tensors, которые point-forward не вызывает; их нельзя молча выкинуть и затем объявить полный strict load. Header/группировка/источники сохранены в `metadata/`. [Точный checkpoint](https://huggingface.co/yuchen0187/Point-SAM/blob/fb2cd5cd8047e3681491d82fc41b880a9a914fc8/model.safetensors).

## Вход и фактическая архитектура

Вход — координатыXYZ и **RGB**, не normals. Training `large.yaml` задаёт **10000 points**. Официальная inference-заготовка центрирует point cloud по mean и делит на максимальный radius, RGB переводит в[0,1]. Для organizer NPZ без цветов допустим только явно экспериментальный neutralRGB adapter (например0.4), а не подменаRGB нормалями. Сохранить original bbox-center/extent как6 train-standardized side scalars. Геометрию не repair/remesh/weld; sampling фиксировать per item. Цветовой domain shift остаётся измеряемым риском. [Inference contract](https://github.com/zyc00/Point-SAM/blob/25f4fd9675479f3c951e830771595855ff7ed466/evaluation/inference.py).

**Обнаружено расхождение:** README рекомендует default512groups×64neighbors; включённый `configs/model/default.yaml`, используемый `large.yaml`, задаёт **1024×256**. Размеры весов это не различают. Для следующего source-faithful training-config probe фиксировать1024×256; вариант512×64 является разрешаемым авторами inference override, а не доказанной exact checkpoint training configuration. Не считать молчаливое уменьшение групп нейтральной оптимизацией. [Model config](https://github.com/zyc00/Point-SAM/blob/25f4fd9675479f3c951e830771595855ff7ed466/configs/model/default.yaml), [README](https://github.com/zyc00/Point-SAM/blob/25f4fd9675479f3c951e830771595855ff7ed466/README.md).

Grouping: native FPS, KNN поXYZ; patch features concatenated relativeXYZ+RGB, локальный PatchEncoder6→512, lift512→1024, learned position MLP по центрам, **24 EVA-L blocks**, output projection1024→256. Для выбранного grouping выходит `[B,1024,256]`; можно использовать standalone classifier pooling без prompt/mask branch. Exact timm version, positional/EVA block behavior и strict key loading ещё не проверены. [Encoder](https://github.com/zyc00/Point-SAM/blob/25f4fd9675479f3c951e830771595855ff7ed466/pc_sam/model/pc_encoder.py), [grouping](https://github.com/zyc00/Point-SAM/blob/25f4fd9675479f3c951e830771595855ff7ed466/pc_sam/model/common.py).

## T4 feasibility: оценки и blockers

Encoder stored tensor lower bounds: **1.141GiB FP32 /0.571GiB FP16**. Full FP32 weights+grads+Adam moments baseline **4.566GiB**, без activations/workspaces. Один `[1,1024,256,512]` grouped hidden tensor —256MiB FP16; один dense self-attention score с16heads и1024tokens —32MiB FP16 на layer. Обе величины способны многократно появляться в backward. Upstream config комментирует batch2 как настройку **24GB GPU**; это не T4 measurement. Batch1 encoder-only на16GB T4 правдоподобен, но не доказан. Future budget suggestion: **cap10GiB/free11GiB**, FP16+GradScaler, efficient SDPA, никакого BF16 допущения. Не менять grouping или trainable blocks автоматически при OOM.

Точные native blockers: `common.py` импортирует `torkit3d` FPS и Chamfer; upstream inference заменяет LayerNorm на Apex `FusedLayerNorm`. Ни одна native dependency не была установлена/скомпилирована. Закреплённые submodules: torkit3d `235ecf60497271136f5552cb45bb7cf75ab1cb09`, Apex `a7de60e57f0534266841e1733262601ad76aaa74`. Возможный ordinary LayerNorm/reference FPS adapter потребует отдельного численного и neighbor-index сравнения; сейчас это не validated equivalence. Старый `pc_sam/model/build.py` ссылается на иные encoder paths; использовать публичную Hydra config path, не объявлять его готовым factory. [Inference](https://github.com/zyc00/Point-SAM/blob/25f4fd9675479f3c951e830771595855ff7ed466/evaluation/inference.py), [fused LayerNorm](https://github.com/zyc00/Point-SAM/blob/25f4fd9675479f3c951e830771595855ff7ed466/pc_sam/utils/torch_utils.py), [grouping](https://github.com/zyc00/Point-SAM/blob/25f4fd9675479f3c951e830771595855ff7ed466/pc_sam/model/common.py).

## Решение

**License/source availability GO; CPU compatibility GO как следующий bounded шаг; GPU/fullcache NO-GO сейчас.** Для перехода нужны exact timm/key schema, подтверждённые1024×256 semantics, deterministic native FPS/KNN на ties/duplicates/реальных points, input smoke на32 train meshes, затем отдельно strict484-tensor load и CPU forward/gradients. Лишь после этого имеет смысл resource smoke и один matched standalone frozen-vs-adapted gate. Actual quality score, runtime и T4 peak отсутствуют; утверждение >19 не обосновано.

Сделаны только HTTP metadata/source запросы и bounded checkpoint-header чтение; ни полного checkpoint, ни GPU, ни Colab/lease/jobs, ни изменений shared trainer. Полного candidate запуска этот отчёт не готовит.
