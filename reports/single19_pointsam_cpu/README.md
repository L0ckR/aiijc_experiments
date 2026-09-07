# Point-SAM: bounded CPU feasibility

**GO для bounded raw adapter и reference grouping; NO-GO для native/pretrained encoder или GPU запуска.** Проверены восемь raw AIC train meshes (fold2), 28,870–99,999 faces. В выборке2 open,2 intersection и5 noisy labels (метки пересекаются),4 объекта с boundary edges,2 с nonmanifold edges,3 с coincident duplicate vertices. Отбор детерминирован: первые два объекта каждой целевой метки из предыдущего32-object raw audit, затем крупнейшие до8. Это feasibility coverage, не оценка качества классификации.

Новые файлы: `src/single19_pointsam_cpu.py`, `scripts/single19_pointsam_cpu_audit.py`, `tests/test_single19_pointsam_cpu.py`. Пять unit tests прошли. GPU скрыт через `CUDA_VISIBLE_DEVICES=''`; `torch.cuda.is_initialized()` до и после —false. Ни checkpoint bytes, ни Colab, ни lease/jobs не использовались. Сеть в этом шаге понадобилась только для небольшого **pinned native FPS Python source**, без установки зависимостей.

## Что теперь измерено

Adapter выдаёт `[10000,3]` XYZ и `[10000,3]` RGB. Uniform area triangle samples из original arrays, локальный SHA256 item-seed, mean centering по sampled points и max-radius normalization. RGB константа0.4; **это не normals**. Raw bbox center/extents и actual sampled mean/radius сохранены отдельно. Вырожденные поверхности не заменяются синтетическими shapes; zero-area, invalid schema/indices/nonfinite coordinates и >100k faces отвергаются. Near-zero faces с cross magnitude≤1e-15 после bbox scaling имеют нулевую sampling weight, original arrays остаются неизменными.

Все8 adapter-повторов совпали побитово после perturbation global NumPy RNG. Исходные vertices/faces остались byte-identical; все точки конечны, max radius≈1, sampled mean≈0. Это не доказывает, что10k samples различают любые connectivity дефекты, и не валидирует neutralRGB относительно цветного pretraining.

В grouping выполнены **точные сохранённые функции `knn_points` и `KNNGrouper` из pinned source**: torch.cdist/topk, center-relativeXYZ, concatRGB. Отсутствующий native FPS заменён отдельным NumPy FP32 reference: start0, first-index argmax tie rule. Никакой выдачи этого stub за native equivalence. Проверены16 object/grouping combinations, каждая дважды: все feature tensors, centers, FPS и KNN indices побитово совпали в текущем CPU environment.

| Grouping | Shape features | Первые8 calls | Mean neighbor point coverage | Mean patch radius |
|---|---|---:|---:|---:|
| Training config1024×256 | `[1,1024,256,6]` | 4.147s | 100% | 0.1734 |
| README512×64 | `[1,512,64,6]` | 2.194s | 99.974% | 0.0921 |

Полный audit (16 adapter calls +32 grouping calls, hash/IO overhead) **11.852s**, process peak RSS **813.23MiB**, включая torch/timm runtime. Group feature+index tensors сами занимают8MiB vs1MiB; peak RSS не является отдельной стоимостью каждого режима. Coverage — доля уже выбранных10k points, вошедших в хотя бы один neighborhood, не coverage mesh surface/дефектов. Полные IDs, hashes, topology, labels и timings: `audit.json`.

## Grouping discrepancy подтверждено, но история checkpoint не восстановлена

Зафиксированный code commit `25f4fd9675479f3c951e830771595855ff7ed466`: `configs/large.yaml` использует `model: default`, а `configs/model/default.yaml` содержит1024 patches и256 neighbors. README рекомендует512×64 для обычного inference. Проверка provenance сверила сохранённые source/config/card hashes с предыдущим candidate decision; они не изменились.

Размеры checkpoint tensors не кодируют число групп и соседей, поэтому точное training setting конкретного файла всё ещё не доказано. Для следующего source-config gate выбирается1024×256;512×64 — явно обозначенный inference override. Измеренное различие среднего neighborhood radius почти1.9× показывает, что это изменение информации, а не только памяти. [Config](https://github.com/zyc00/Point-SAM/blob/25f4fd9675479f3c951e830771595855ff7ed466/configs/model/default.yaml), [README](https://github.com/zyc00/Point-SAM/blob/25f4fd9675479f3c951e830771595855ff7ed466/README.md).

## Native dependency status

Текущие версии: PyTorch2.14.0+cu130, timm1.0.29. `find_spec` не находит **torkit3d, Apex, torch_cluster**, package metadata отсутствует. Torch-cluster здесь записан для контекста других point lanes; точный Point-SAM path требует torkit3d, не его взаимозамену.

Pinned torkit3d `235ecf60497271136f5552cb45bb7cf75ab1cb09` вызывает `_C.sample_farthest_points_cuda` напрямую; native CPU fallback в Python wrapper отсутствует. Source группировщика также импортирует native Chamfer даже если наш encoder-only путь его не вызывает. Upstream inference применяет Apex FusedLayerNorm. Поэтому source-only успешные CPU KNN/features не разблокируют официальный encoder import/native FPS. Установка/компиляция или изменение активного PyTorch не выполнялись. [Pinned native wrapper](https://github.com/Jiayuan-Gu/torkit3d/blob/235ecf60497271136f5552cb45bb7cf75ab1cb09/torkit3d/ops/sample_farthest_points.py).

## T4/SDPA: analytic, не измеренный GPU peak

Предыдущий checked safetensors header подтверждает484 pc_encoder tensors /306,413,480 elements. Нижние границы веса:1.141GiB FP32 /0.571GiB FP16; FP32 weights+gradients+Adam moments **4.566GiB**. Сохранённый исходник установленного timm EVA factory подтверждает width1024,24blocks,16heads. Attention source содержит как SDPA, так и dense matmul branch; наличие SDPA API не гарантирует выбранный T4 backend.

| Один tensor, batch1 | Config1024×256 | README512×64 |
|---|---:|---:|
| FP16 grouped hidden G×K×512 | 256MiB | 32MiB |
| FP32 cdist G×10000 | 39.06MiB | 19.53MiB |
| FP16 dense attention16×G×G, один layer | 32MiB | 8MiB |

Несколько saved activations/workspaces плюс24layers и optimizer превышают эти single-tensor оценки. Source config ориентирует batch2 на24GB GPU, не T4. Возможный будущий batch1 encoder-only cap10GiB/free11GiB остаётся **предложением**, не доказанной вместимостью. Требовать FP16+GradScaler и efficient SDPA, запретить тихий dense fallback; OOM →stop без автоматического уменьшения grouping. Проверки T4 memory/backend, strict pretrained loading и numerical native equivalence отсутствуют.

## Tests и итог

Пять tests покрывают open-triangle preservation, RNG isolation, RGB contract, centering/unit radius, raw-scale side information, separate item seeds, degenerate/schema/index/budget rejection, FPS ties/duplicates и проверяемые geometric KNN sets/relativeXYZ+RGB features pinned grouping source. Конфигурационный конфликт и source provenance проверяются assertions в audit script.

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv/bin/python -m unittest discover -s tests -p 'test_single19_pointsam_cpu.py'
.venv/bin/python scripts/single19_pointsam_cpu_audit.py
```

**Raw bounded adapter GO; pinned CPU grouping-with-reference-FPS GO; native/pretrained/GPU/full-dataset NO-GO.** Остаются native FPS/KNN ties compatibility, exact timm+484-key strict loading, LayerNorm compatibility, larger-mesh adapter, neutralRGB domain test и real T4 peak. >19 local не измерялось и не утверждается. Предыдущая лицензия exact author checkpoint Apache-2.0/sourceMIT остаётся metadata finding, без загрузки полного1.24GB файла.
