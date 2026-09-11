"""Author the distributable notebook as ordinary, visible Python cells.

This development-only builder is never called or required by the notebook.
"""
from __future__ import annotations

import ast
import hashlib
from pathlib import Path
import textwrap

import black
import nbformat


ROOT = Path(__file__).resolve().parents[1]
PARTS = ROOT / "notebooks/_stack7_native_parts"
OUTPUT = ROOT / "notebooks/stack7_native_colab.ipynb"
FILES = ["preprocessing.py", "neural.py", "neural_training.py", "validation.py", "pipeline.py"]
cells = []


def md(text):
    cells.append(nbformat.v4.new_markdown_cell(textwrap.dedent(text).strip()))


def code(text, tag="definitions"):
    text = textwrap.dedent(text).strip() + "\n"
    text = black.format_str(text, mode=black.Mode(line_length=100))
    ast.parse(text)
    cells.append(nbformat.v4.new_code_cell(text, metadata={"tags": [tag]}))


def parts(filename, excluded=()):
    """Inline actual definitions as text, not a payload, loader or emitted file."""
    source = (PARTS / filename).read_text()
    nodes = ast.parse(source).body
    group = []
    for node in nodes:
        if not isinstance(node, (ast.FunctionDef, ast.ClassDef)) or node.name in excluded:
            continue
        first_line = min([node.lineno] + [x.lineno for x in getattr(node, "decorator_list", [])])
        block = "\n".join(source.splitlines()[first_line - 1 : node.end_lineno])
        if group and sum(len(x) for x in group) + len(block) > 5500:
            code("\n\n\n".join(group))
            group = []
        group.append(block)
    if group:
        code("\n\n\n".join(group))


def main():
    md("""
    # Stack7 — полное решение в одном ноутбуке

    Предобработка исходных мешей и изображений → семь базовых моделей → вложенная
    валидация → обучение метамодели → полный refit → `submission.csv`.
    **Весь исполняемый код находится в обычных ячейках этого ноутбука.**
    Репозиторий, скрипты, архив с кодом, готовые признаки, обученные головы,
    OOF-предсказания и старый submission для запуска не нужны.

    Единственный пользовательский вход — **исходные данные**. Ниже меняется только
    `DATA_INPUT`: путь к папке организаторов, TAR или ZIP. Библиотеки и публичные
    предобученные веса автоматически загружаются по зафиксированным версиям.

    Воспроизводится рецепт текущего лидера с сообщённым LB **14.59367**:
    SigLIP + DINOv2 + три ConvNeXt + два источника CatBoost; 6 исходных ракурсов.
    Историческая вложенная оценка — **14.252818**. Это сведения о прежнем запуске,
    а не обещание идентичного CSV или результат нового запуска этого ноутбука.
    Проверки переноса кода выполнены локально; полный запуск в Colab ещё не выполнен.

    Выберите **GPU** в Colab и выполняйте ячейки сверху вниз. Полная валидация
    содержит 84 обучения источников, затем выполняются ещё 7 полных refit.
    Это длительный расчёт, рассчитанный на возобновление между сессиями.
    На диске нужны десятки гигабайт для данных и дополнительные десятки для моделей;
    при распаковке архива сохраняются и архив, и распакованные файлы.
    """)
    md("""
    ## 1. Зависимости в текущем ядре

    Устанавливаются обычные пакеты Python. Код проекта не скачивается и не запускается.
    Если эта ячейка попросит перезапуск ядра после замены уже импортированной библиотеки,
    выберите «Перезапустить сеанс», затем снова выполняйте ноутбук с начала.
    """)
    code('''
    import sys
    import subprocess
    from importlib.metadata import version, PackageNotFoundError

    PINNED_PACKAGES = {
        "torch": "2.14.0", "torchvision": "0.29.0", "numpy": "2.5.2",
        "pandas": "3.0.5", "Pillow": "12.3.0", "timm": "1.0.29",
        "catboost": "1.2.10", "scikit-learn": "1.9.0", "scipy": "1.18.1",
        "joblib": "1.6.0", "iterative-stratification": "0.1.9",
        "huggingface-hub": "1.30.0", "safetensors": "0.8.0",
        "networkx": "3.6.1", "tqdm": "4.70.0",
    }
    if sys.version_info < (3, 12):
        raise RuntimeError("This recipe requires Python 3.12 or newer")
    module_names = {"Pillow": "PIL", "scikit-learn": "sklearn",
                    "iterative-stratification": "iterstrat", "huggingface-hub": "huggingface_hub"}
    missing = []
    loaded_changed = []
    for package, required_version in PINNED_PACKAGES.items():
        try:
            installed = version(package).split("+")[0]
        except PackageNotFoundError:
            installed = None
        if installed != required_version:
            missing.append(f"{package}=={required_version}")
            if module_names.get(package, package) in sys.modules:
                loaded_changed.append(package)
    if missing:
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", *missing], check=True)
    if loaded_changed:
        raise RuntimeError("Restart the Colab session, then run from the first cell: " + ", ".join(loaded_changed))
    print("Pinned dependencies are installed in this notebook kernel.")
    ''', "setup")
    md("""
    ## 2. Единственный вход: данные

    Укажите папку с исходным `train.csv`, подкаталогами `train/`, `test/`
    и парами PNG/NPZ либо путь к TAR/ZIP с этой структурой. Допустим один внешний
    каталог-обёртка, например `AIC_data/`. Если есть `test.csv` или образец submission,
    используется только его `item_id`; значения ответов из образца игнорируются.
    В официальном архиве без CSV теста порядок восстанавливается из имён файлов
    и проверяется по контрольной сумме официального списка 669 ID.

    Для Google Drive используйте путь `/content/drive/MyDrive/...`; диск подключится
    обычным интерфейсом Colab. Выходные файлы сохраняются в соседнюю папку
    `stack7_native_output`. Если данные лежат в `/content`, результаты исчезнут
    при удалении виртуальной машины; для продолжения между сессиями положите данные на Drive.
    """)
    code('''
    from pathlib import Path

    DATA_INPUT = "/content/drive/MyDrive/AIC_data.tar"  # Единственный параметр пользователя.
    OUTPUT_DIR = Path(DATA_INPUT).parent / "stack7_native_output"
    ''', "configuration")
    imports = []
    constants = []
    for filename in FILES:
        text = (PARTS / filename).read_text()
        for node in ast.parse(text).body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                if isinstance(node, ast.ImportFrom) and node.module == "__future__":
                    continue
                line = ast.get_source_segment(text, node)
                if line not in imports:
                    imports.append(line)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                constants.append(ast.get_source_segment(text, node))
    code("\n".join(imports), "imports")
    digest = hashlib.sha256()
    digest.update(Path(__file__).read_bytes())
    for filename in FILES:
        digest.update((PARTS / filename).read_bytes())
    constants.extend([
        "TARGET_COLUMNS = STACK7_NATIVE_TARGETS.copy()",
        "SOURCES = ['siglip_current', 'dino_current', 'stat_current', 'convnext_base', 'convnext_run_a', 'convnext_geometry', 'convnext_run_b']",
        "CPU_SOURCES = ['stat_current', 'convnext_geometry']",
        "GPU_SOURCES = [source for source in SOURCES if source not in CPU_SOURCES]",
        f"NOTEBOOK_CODE_SHA256 = {digest.hexdigest()!r}",
    ])
    md("""
    ### Зафиксированный рецепт

    Эти константы описывают лидера: архитектуры, размер изображений, эпохи, batch,
    learning rate и SHA256 публичных весов. Они уже включены в ноутбук.
    """)
    code("\n\n".join(constants), "configuration")
    code('''
    if str(DATA_INPUT).startswith("/content/drive/"):
        from google.colab import drive
        drive.mount("/content/drive")
    if not Path(DATA_INPUT).exists():
        raise FileNotFoundError(f"Put the original data at DATA_INPUT: {DATA_INPUT}")
    if not torch.cuda.is_available():
        raise RuntimeError("In Colab select Runtime → Change runtime type → GPU")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__, "CUDA:", torch.version.cuda)
    print("Outputs:", OUTPUT_DIR)
    ''', "execution")
    md("""
    ## 3. Предобработка исходных объектов

    Далее приведён весь код: проверка покрытия ID, распаковка данных, разбор NPZ,
    87 исходных геометрических признаков, сваренная топология, расширенная статистика,
    анализ шести изображений и взаимодействия признаков. Итоговая расширенная таблица
    содержит 808 столбцов до очистки внутри обучающей выборки.

    Исходная геометрия сохраняется. Ограничение числа граней в статистических расчётах
    воспроизводит рецепт лидера; недостоверные признаки прореженной сетки маскируются.
    Признаки, медианы, средние и стандартные отклонения, зависящие от train-выборки,
    определяются отдельно внутри каждого обучения и не используют held-метки.

    Объекты обрабатываются по одному на worker, очередь ограничена `2 × workers`.
    Промежуточные словари признаков сохраняются в JSON по объектам; таблица собирается
    вторым проходом. В памяти остаются числовые признаки, а не весь набор мешей и PNG.
    """)
    parts("preprocessing.py", excluded=("fit_cpu_source", "replay_cpu_source", "stack7_native_FeatureCleaner"))
    md("### 3.1. Проверка и подготовка данных")
    code('''
    DATA = prepare_raw_data(DATA_INPUT, OUTPUT_DIR)
    TRAIN_LABELS = DATA["train_labels"]  # Сохраняем порядок исходного train.csv для внешних folds.
    print("Train:", len(DATA["train_ids"]), "Test:", len(DATA["test_ids"]))
    print(TRAIN_LABELS.sum().to_string())
    ''', "execution")
    md("### 3.2. Извлечение геометрии и статистики")
    code('''
    GEOMETRY = build_geometry_tables(DATA, workers=2)
    assert GEOMETRY["raw_train"].shape == (8964, 87)
    assert GEOMETRY["train"].shape == (8964, 808)
    assert GEOMETRY["test"].shape == (669, 808)
    print("Raw geometry:", GEOMETRY["raw_train"].shape)
    print("Extended geometry:", GEOMETRY["train"].shape)
    ''', "execution")
    md("""
    ## 4. Модели и обучение — весь код

    SigLIP и DINO используют frozen-дескрипторы для 40 эпох разогрева головы,
    затем 3 эпохи дообучения последних четырёх блоков. Для ConvNeXt выполняются
    8 эпох обучения. Каждый CatBoost-источник содержит 11 бинарных классификаторов.
    Все источники обучают отдельный выход `quality`; далее для каждого выхода
    обучается логистическая метамодель по семи одноимённым вероятностям.

    Изображения читает `NativeSixViewDataset`, а frozen-дескрипторы —
    `NativeFrozenDescriptorDataset`: `.npy` открыт как read-only memmap, в float32
    преобразуется только запрошенный объект. Разогрев головы получает батчи по 64
    через DataLoader, без копирования всех дескрипторов train в оперативную память.
    В RAM также находятся веса, небольшие таблицы признаков и рабочие буферы.
    """)
    # Keep preprocessing learned on fit rows next to model definitions.
    text = (PARTS / "preprocessing.py").read_text()
    selected = {"fit_cpu_source", "replay_cpu_source", "stack7_native_FeatureCleaner"}
    for node in ast.parse(text).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in selected:
            code(ast.get_source_segment(text, node))
    parts("neural.py")
    parts("neural_training.py")
    md("### 4.1. Публичные предобученные веса")
    code('''
    WEIGHTS = download_neural_backbones(OUTPUT_DIR)
    DESCRIPTORS = {}
    ''', "execution")
    md("### 4.2. Frozen-дескрипторы SigLIP")
    code('''
    DESCRIPTORS["siglip_current"] = extract_native_descriptors("siglip_current", DATA, WEIGHTS, OUTPUT_DIR)
    print(DESCRIPTORS["siglip_current"]["shape"])
    ''', "execution")
    md("### 4.3. Frozen-дескрипторы DINO")
    code('''
    DESCRIPTORS["dino_current"] = extract_native_descriptors("dino_current", DATA, WEIGHTS, OUTPUT_DIR)
    print(DESCRIPTORS["dino_current"]["shape"])
    ''', "execution")
    md("""
    ## 5. Валидация, стекинг и калибровка — весь код

    Конкурсная метрика: **10 × F1(quality=1) + 10 × weighted F1(10 дефектов)**,
    где веса дефектов равны их support в проверяемой выборке.

    В каждом из трёх внешних folds: обучающая часть делится на development и calibration;
    три внутренних обучения дают OOF для development; на нём обучается метамодель.
    Пороги настраиваются только на calibration. Внешняя held-часть используется
    только для итоговой оценки. Внешние folds восстанавливаются из исходного порядка
    строк train.csv; внутри обучения используется исторический сортированный порядок ID.

    Завершённые этапы повторно используются только при совпадении контрольных сумм
    данных и рецепта. Прерванное обучение источника начинается заново; сохранённые
    завершённые источники остаются доступными. Код ниже также сохраняет модели
    и при полном refit сравнивает повторный inference загруженных checkpoint.
    """)
    parts("validation.py", excluded=("run_native_stack7",))
    parts("pipeline.py")
    md("### 5.1. Контракт данных и разбиения")
    code('''
    RECIPE_HASH = native_data_contract(DATA)
    PLAN = get_nested_plan(expected_fold_ids_sha256="14105d05e9c6bdfed1ac189ca4b2deb162c23d5e79792789c2594c908571fadb")
    native_json_write(OUTPUT_DIR / "nested_plan.json", PLAN)
    print(pd.DataFrame([{"outer": x["outer"], "development": len(x["dev_ids"]),
                         "calibration": len(x["cal_ids"]), "held": len(x["held_ids"])}
                        for x in PLAN["outer_splits"]]).to_string(index=False))
    JOBS = {}
    ''', "execution")
    md("### 5.2. Вложенное обучение CPU-источников")
    code('''
    JOBS = run_nested_sources(PLAN, RECIPE_HASH, sources=CPU_SOURCES, jobs=JOBS)
    print("Completed nested jobs:", len(JOBS), "/ 84")
    ''', "execution")
    for source in ["siglip_current", "dino_current", "convnext_base", "convnext_run_a", "convnext_run_b"]:
        md(f"### 5.3. Вложенное обучение `{source}`")
        code(f'''JOBS = run_nested_sources(PLAN, RECIPE_HASH, sources=[{source!r}], jobs=JOBS)
print("Completed nested jobs:", len(JOBS), "/ 84")''', "execution")
    md("### 5.4. Независимая вложенная оценка ансамбля")
    code('''
    VALIDATION = evaluate_nested_stack7(PLAN, JOBS)
    print(pd.DataFrame([{"outer": x["outer"], **{k: x["metrics"][k]
                         for k in ("quality_f1", "artefacts_f1", "score")}}
                        for x in VALIDATION["records"]]).to_string(index=False))
    print("Pooled nested score:", VALIDATION["metrics"]["score"])
    print("Historical nested score for reference: 14.252818")
    print("The result above is the newly measured local result; LB is unknown.")
    ''', "execution")
    md("""
    ## 6. Полный refit для submission

    Теперь каждый из семи источников обучается на **всех 8964 train-объектах**.
    Epochs и параметры остаются зафиксированными; test-метки нигде не используются.
    Каждый сохранённый источник заново загружается, и его предсказания проверяются
    на совпадение с результатом сразу после обучения.
    """)
    code('''
    FULL_PARTS = {}
    FULL_PARTS = run_full_refits(DATA["test_ids"], RECIPE_HASH, sources=CPU_SOURCES, parts=FULL_PARTS)
    print("Full refit sources:", list(FULL_PARTS))
    ''', "execution")
    for source in ["siglip_current", "dino_current", "convnext_base", "convnext_run_a", "convnext_run_b"]:
        md(f"### Полный refit `{source}`")
        code(f'''FULL_PARTS = run_full_refits(DATA["test_ids"], RECIPE_HASH, sources=[{source!r}], parts=FULL_PARTS)
print("Full refit sources:", list(FULL_PARTS))''', "execution")
    md("""
    ## 7. Финальная метамодель и submission

    Финальная метамодель обучается на всех OOF-предсказаниях train. Её crossfit
    используется для финальной калибровки; это **не ещё одна независимая оценка**.
    Независимая оценка уже сохранена в разделе 5.4.
    """)
    code('''
    fold_by_id = {item: outer["outer"] for outer in PLAN["outer_splits"] for item in outer["held_ids"]}
    OUTER_FOLD = np.asarray([fold_by_id[item] for item in PLAN["item_ids"]], dtype=np.int8)
    DEPLOYMENT = fit_deployment_stack(VALIDATION["base7_oof"], OUTER_FOLD)
    TEST_PARTS = stack_full_refit_parts(FULL_PARTS)
    SUBMISSION = export_submission(DATA["test_ids"], TEST_PARTS, DEPLOYMENT)
    print(SUBMISSION.head().to_string(index=False))
    ''', "execution")
    md("### 7.1. Контроль готового файла и скачивание")
    code('''
    SUMMARY = verify_native_submission(OUTPUT_DIR / "submission.csv", DATA, VALIDATION["metrics"])
    print(json.dumps(SUMMARY, indent=2, ensure_ascii=False))
    print("Ready:", OUTPUT_DIR / "submission.csv")
    from google.colab import files
    files.download(str(OUTPUT_DIR / "submission.csv"))
    ''', "execution")
    md("""
    В `OUTPUT_DIR` остаются признаки и frozen-дескрипторы, разбиения, истории обучения,
    checkpoints, OOF, рецепты калибровки, финальная метамодель, проверки повторного
    inference и `submission.csv`. Контрольные суммы связывают результаты с исходными
    данными и версией кода ноутбука. После получения LB запишите его отдельно:
    ноутбук не может вычислить скрытую конкурсную оценку.
    """)
    for index, cell in enumerate(cells):
        cell["id"] = f"stack7-{index:03d}"
    notebook = nbformat.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
        "accelerator": "GPU", "colab": {"provenance": [], "name": OUTPUT.name},
    })
    nbformat.validate(notebook)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(notebook, OUTPUT)
    print(f"Wrote {OUTPUT}: {len(cells)} ordinary cells; {OUTPUT.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
