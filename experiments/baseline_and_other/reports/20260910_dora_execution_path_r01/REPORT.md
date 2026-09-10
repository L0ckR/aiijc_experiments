# DORA: реальный локальный путь исполнения, 2026-09-10

**Вывод: доступный native-runtime теперь найден и проверен, поэтому прежний технический блокер «нет torch_cluster» устарел. Готового исполняемого DORA encoder ещё нет.** Следующий разумный шаг — небольшой изолированный encoder adapter с закрытым списком импортов, проверкой происхождения используемых исходников и CPU-проверкой схемы. Затем возможен один ограниченный resource smoke. Это не разрешение считать DORA воспроизведённой или запускать классификацию на всём наборе.

В этом обзоре прочитаны AGENTS.md, challenge-experiment SKILL.md, соглашения экспериментов и текущие центральные индексы. Модель не загружалась, зависимости не устанавливались, GPU не инициализировалась. Выполнена одна CPU-проверка уже существующего runtime; записан только этот отчёт. Общие реестр и ANALYSIS.md принадлежат root. Исторические `reports/single19_*` сохранены согласно исключению кампании.

## Физически доступное окружение

Проверенный executable: `/mnt/c/Users/doly2/ai_challenge_runtimes/pointnext_native_r01/bin/python`. Это symlink на `/mnt/c/Users/doly2/ai_challenge_runtimes/3d_paqa/venv/bin/python`; site-packages PointNeXt использует `readonly_paqa.pth`. Это существующий runtime, его файлы менять не требуется.

| Компонент | Фактически проверенное значение |
|---|---|
| Python | 3.10.18 |
| Torch | 2.1.0+cu118 |
| torch_cluster | 1.6.3+pt21cu118 |
| NumPy | 1.26.4 |
| einops | 0.8.1 |
| `torch.load` | параметр `weights_only` существует |
| SDPA | `torch.backends.cuda.sdp_kernel` существует |
| native CPU FPS | квадрат из четырёх XYZ, ratio=.5, random_start=False → `[0, 3]` |
| GPU в проверке | `torch.cuda.is_initialized() == False` |

Проверка выполнялась с `PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''` и `python -B`; модели не создавались. Torch находится в `/mnt/c/Users/doly2/ai_challenge_runtimes/3d_paqa/venv/lib/python3.10/site-packages/torch/`; FPS — в `/mnt/c/Users/doly2/ai_challenge_runtimes/pointnext_native_r01/lib/python3.10/site-packages/torch_cluster/`.

Ранее реальный native GPU resource PointNeXt на 16 объектах уже завершился за 56.483 с: [первичный отчёт](../../../dino/reports/20260910_pointnext_native_gpu_resource_r01/REPORT.md). Это свидетельство работы данного CUDA-runtime, **не проверка DORA SDPA, VRAM или checkpoint**. [CPU import results](../../../dino/reports/20260910_pointnext_native_runtime_r01/cpu_import_results.json) и [binary manifest](../../../dino/reports/20260910_pointnext_native_runtime_r01/runtime_binary_manifest.json) сохраняют native paths и hashes. Действующая проектная `.venv` имеет Torch 2.14.0+cu130; её изменять или подмешивать в неё cu118 native binaries нельзя.

Исходный пример из старого readiness использует `torch.nn.attention.sdpa_kernel`, отсутствующий в этом старом API. Для предложенного isolated runner нужен `torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=False, enable_mem_efficient=True)`. Наличие контекстного менеджера ещё не доказывает поддержку нужных форм: её установит только фактический capped forward; плотный math fallback запрещён. Версия Torch 2.1 отличается от upstream-рецепта Torch 2.4.0/cu121 и должна называться портом окружения.

## Checkpoint и источники

Точный кандидат: `Seed3D/Dora-VAE-1.1`, revision `7187b01c78e1bd4a2ddf8301f145f5dc98ac2c22`, файл `dora_vae_1_1.ckpt`, **2,242,846,617 bytes**, SHA256 `13e1d66f690c9c3f8e2a584af0966060a06175aa63525a6e3f33d1f00ad9ce84`. Код закреплён на `a166e21e900cf1e1230a67db2efc8b5a2c022e7d`. Локальные первичные данные: `reports/single19_dora_metadata/hf.json`, `weights_README.md`, `LICENSE`, `github.json`; hashes уже находятся в `reports/single19_dora_readiness.json`. В осмотренных каталогах staged checkpoint отсутствует; глобальный поиск по всем дискам не выполнялся. Предложенное будущее место: `/mnt/c/Users/doly2/ai_challenge_artifacts/pretrained/dora/` — **planned**, не существующий подтверждённый checkpoint.

Корневой код DORA и прочитанные encoder/attention/perceiver/Fourier файлы явно заявляют Apache-2.0; локальная карточка весов отдельно заявляет `license: apache-2.0`. [Официальная лицензия DORA](https://github.com/Seed3D/Dora/blob/a166e21e900cf1e1230a67db2efc8b5a2c022e7d/LICENSE), [checkpoint card](https://huggingface.co/Seed3D/Dora-VAE-1.1/tree/7187b01c78e1bd4a2ddf8301f145f5dc98ac2c22).

Это не закрывает автоматически весь путь `import craftsman`. Его `__init__.py` eagerly импортирует `data, models, systems` и Lightning. `autoencoders/utils.py` дополнительно импортирует `mcubes`, `skimage`, `diso`, matplotlib, joblib, trimesh и утилиты проекта; typing тянет jaxtyping, OmegaConf и typeguard; BaseModule — config/misc и `get_device()`. Часть этих импортов не нужна для encoder inference. Полный transitive import/license closure такого пути здесь **не установлен**; ставить весь requirements.txt ради одного encoder не предлагается. [Pinned typing](https://github.com/Seed3D/Dora/blob/a166e21e900cf1e1230a67db2efc8b5a2c022e7d/pytorch_lightning/craftsman/utils/typing.py), [BaseModule](https://github.com/Seed3D/Dora/blob/a166e21e900cf1e1230a67db2efc8b5a2c022e7d/pytorch_lightning/craftsman/utils/base.py).

Практический минимальный adapter может содержать только FourierEmbedder, init_linear/MLP, attention blocks, Perceiver, dual encoder и pre_kl с исходными именами параметров. Импорты — Python stdlib, Torch (BSD-3), NumPy (BSD-3), einops (MIT), torch_cluster (MIT). Сохранить все применимые copyright/license notices и явно отметить изменения. `checkpoint.py` ссылается на OpenAI guided-diffusion: его указанный revision имеет MIT. [DORA checkpoint provenance](https://github.com/Seed3D/Dora/blob/a166e21e900cf1e1230a67db2efc8b5a2c022e7d/pytorch_lightning/craftsman/utils/checkpoint.py), [MIT source license](https://github.com/openai/guided-diffusion/blob/22e0df8183507e13a7813f8d38d51b072ca1e67c/LICENSE), [torch_cluster MIT](https://github.com/rusty1s/pytorch_cluster/blob/1.6.3/LICENSE). Это список прикладных исходников, а не заявление, что каждая системная бинарная библиотека runtime имеет permissive license: например, NumPy wheel содержит отдельные notices GCC runtime/LGPL.

**Michelangelo caveat остаётся открытым, а не автоматически разрешённым или запрещённым.** DORA README признаёт архитектурное влияние Michelangelo. У текущего Michelangelo root LICENSE — GPL-3; его transformer source структурно похож. Но из ссылки на архитектуру нельзя вывести, что DORA Apache-файлы обязательно являются GPL-кодом, и из Apache header нельзя доказать отсутствие сторонних условий. Прямого Python-импорта пакета `michelangelo` в изученном encoder path нет. Для строгого требования «только permissive source» перед переносом надо ограниченно сопоставить используемые encoder/attention/Fourier блоки с их источниками и лицензиями, включая возможный общий permissive предшественник, либо получить явное подтверждение происхождения. Этот обзор не выдаёт юридического заключения. [Michelangelo license](https://github.com/NeuralCarver/Michelangelo/blob/main/LICENSE), [transformer source](https://github.com/NeuralCarver/Michelangelo/blob/main/michelangelo/models/modules/transformer_blocks.py). Эти две ссылки просмотрены 2026-09-10 и не закреплены immutable commit; это ограничение доказательства.

## FPS и точность воспроизведения

В pinned DORA encoder при `split='val'` выбирается **1024 FPS точки каждой ветви**, затем queries объединяются в **2048**. Обе cross-attention ветви получают все 2048 queries. `num_latents=256` это не сокращает. Обе исходные функции `fps(...)` вызываются без `random_start`: в установленном torch_cluster default **True**.

Для повторяемого smoke сохранять native GPU FPS и исходный random-start policy: перед каждым полным повтором восстановить одинаковые CPU/CUDA Torch и NumPy RNG states, сохранить оба массива из 1024 indices и сравнить их точно. Переход на start-zero надо именовать отдельным adapter, даже если он удобен.

Обычный pure-PyTorch FPS с `argmax` **не является точной заменой native CUDA FPS**, даже для одной формы нельзя обещать совпадение до сравнения индексов. В CUDA kernel поиск распределён по 256 lanes; равные расстояния разрешаются порядком lane/reduction, а не обязательно минимальным глобальным индексом. Начальная точка берётся из CUDA RNG; порядок floating-point сумм также важен. Эмуляция этих правил в PyTorch теоретически возможна, но без native сравнения не доказывает equivalence и здесь не нужна: native runtime уже доступен. [Pinned CUDA FPS source](https://github.com/rusty1s/pytorch_cluster/blob/1.6.3/csrc/cuda/fps_cuda.cu).

## Один последующий bounded smoke

После закрытия source provenance и изготовления adapter: один заранее фиксированный fold2 raw mesh `/home/lockr/projects/ai_challenge_main_stage/data/AIC_data/train/c9a12e52-789b-4835-9353-43cbc418b4b2.npz`. Он уже есть в `reports/single19_dora_raw_policy/audit.json`: 67,518 faces, 7,060 boundary edges, 1,505 qualifying sharp edges, 3,170 coincident extra vertices; fallback отсутствует. SHA256 NPZ `4a0bdaf6912cfac65d010ed7dce71a4f861c59256508ef795f16bbff161956bb` должен быть перепроверен перед выполнением.

1. Применить существующий `src/single19_dora_raw_policy.py::sample_raw_policy`, `normal_policy='face'`, 32,768 точек в каждой ветви. Сохранить raw bytes/hash, bbox center/extents/scale, hashes двух `[32768,6]` float32 XYZ+normal arrays. Не ремонтировать, не сваривать, не переворачивать winding. Существующий sampler рассчитан только на ≤100,000 faces; это не full-dataset решение. Он сохраняет нормали граней исходного winding, но не гарантирует попадание конечной выборки в каждый дефект.
2. Stage только закреплённый checkpoint после verification размера и полного SHA256; CPU `torch.load(..., weights_only=True)`, fail closed. Инвентаризировать все ключи и shapes. Проверить всю известную модельную схему `shape_model.*` строго; либо явно отделить encoder/pre_kl и проверять их exact expected key set/shape с `strict=True`, сохранив inventory исключённых decoder keys. Последнее нельзя называть full-checkpoint strict replication. Никаких silent missing keys, resize, random initialized weights или произвольного unsafe-pickle fallback.
3. Только batch1, eval/inference, FP16 autocast, native FPS на float32 XYZ, исходные 32,768+32,768 входов и 2048 queries. На GPU перемещать encoder/pre_kl; decoder не выполнять. Fourier config: 8 частот, `include_pi=false`; width768, 12 heads, 8 encoder blocks, `qkv_bias=false`, `use_ln_post=true`. Эти поля брать из pinned YAML, а не дефолтов класса.
4. Два повтора одного объекта с восстановлением RNG; posterior **mean** `pre_kl(h).chunk(2,-1)[0]`, без posterior sampling. Проверки shapes `[1,2048,768]` и `[1,2048,64]`, finite на входах и выходах, exact FPS indices. Сохранить max absolute difference выходов и hash; zero difference проверяется, а не предполагается по одному seed. В памяти учитывать warmup и весь forward.
5. Взять существующий GPU lease, проверить ≥9 GiB free, cap8 GiB allocated, внешний timeout300 s на ресурсный процесс. Принудительно efficient SDPA без math fallback; сохранить backend/версии, elapsed time, CUDA allocated/reserved peak. OOM/unsupported SDPA/timeout/несовместимые keys → smoke failed, без автоматического уменьшения tokens или точек.

Нормали и sharp distribution raw-v1 специально отличаются от официального Blender preprocessing; watertight conversion не применяется. Поэтому даже успешный результат будет **DORA raw-domain encoder adapter resource smoke**, не точная реплика pretrained input pipeline. Строгое повторение модели и испытание полезности raw-domain признаков — разные утверждения.

Ни один forward DORA этим обзором не выполнен; ни local score, ни прирост, ни прогноз достижения >19 не получены. Самый маленький следующий шаг сейчас — закрыть происхождение выбранных исходных блоков и подготовить import-isolated CPU schema adapter. После этого один описанный smoke даст первое действительное свидетельство исполнения DORA на доступной 16GB GPU.
