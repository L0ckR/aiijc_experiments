"""Build a source-embedded, data-only Colab reproduction of the Stack7 leader.

Historical files are never edited. The payload records every copied source hash
and the three path-only adaptations needed outside the author's Windows volume.
"""
from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import importlib.metadata
import io
import json
from pathlib import Path
import subprocess
import sys
import textwrap
import zipfile

ROOT = Path(__file__).resolve().parents[1]
RUN_ID = '20260910_stack7_colab_end_to_end_r01'
REPORT = ROOT / 'experiments/ensembles/reports' / RUN_ID
FULL = ROOT / 'experiments/ensembles/reports/20260909_stack7_full_refit_r01'
NESTED = ROOT / 'experiments/ensembles/reports/20260908_nested_seven_producers_r02'
SOURCES = ['siglip_current', 'dino_current', 'stat_current', 'convnext_base',
           'convnext_run_a', 'convnext_geometry', 'convnext_run_b']
ENTRYPOINTS = [
    'colab_stack7_preprocess', 'colab_stack7_pipeline', 'build_features',
    'build_topology', 'build_stat_features', 'extract_dinov2_views',
    'prepare_nested_seven_splits', 'nested_seven_cpu_producer',
    'nested_seven_gpu_producer', 'nested_seven_gpu_producer_v2',
    'run_nested_seven_queue_r02', 'replay_nested_seven_cpu_producer',
    'replay_nested_seven_gpu_producer_r02', 'evaluate_nested_seven_stack_r02',
    'refit_seven_cpu_producer', 'refit_seven_gpu_producer',
    'replay_refit_seven_cpu', 'replay_refit_seven_gpu',
    'package_seven_full_refit', 'build_refit_seven_meta',
    'export_refit_seven_stack', 'validate_submission', 'audit_seven_full_refit_submission',
]
PATCH_FILES = {f'scripts/{name}.py' for name in (
    'nested_seven_gpu_producer', 'nested_seven_gpu_producer_v2', 'refit_seven_gpu_producer')}
PATH_GUARD = ("    if not str(checkpoint_dir.resolve()).startswith('/mnt/c/'):\n"
              "        raise ValueError('GPU checkpoints must use the external Windows volume')\n")


def sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def encoded_json(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode()


def source_closure(seeds: set[str]) -> set[str]:
    """Find local imports, including old entrypoints' unqualified script imports."""
    found, pending = set(), list(seeds)
    while pending:
        name = pending.pop()
        if name in found:
            continue
        path = ROOT / name
        if not path.is_file():
            raise FileNotFoundError(path)
        found.add(name)
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            modules = []
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ''
                if node.level:
                    parts = list(Path(name).parent.parts)
                    module = '.'.join(parts[:len(parts)-node.level+1] + ([module] if module else []))
                modules = [module, *[module + '.' + a.name for a in node.names]]
            for module in modules:
                rel = module.replace('.', '/')
                for candidate in (rel + '.py', rel + '/__init__.py', 'scripts/' + rel + '.py'):
                    if candidate.startswith(('src/', 'scripts/')) and (ROOT/candidate).is_file():
                        pending.append(candidate)
    return found


def build_payload():
    files, provenance = {}, {}
    for name in sorted(source_closure({f'scripts/{x}.py' for x in ENTRYPOINTS})):
        original = (ROOT/name).read_bytes()
        content = original
        adaptations = []
        if name in PATCH_FILES:
            if original.decode().count(PATH_GUARD) != 1:
                raise ValueError(f'Historical path guard changed: {name}')
            content = original.decode().replace(PATH_GUARD,
                '    # Portable bundle: configured model-root containment is enforced above.\n').encode()
            adaptations.append('Remove Windows-volume-only restriction; retain configured model-root containment.')
        files[name] = content
        provenance[name] = {'repository_sha256': sha(original), 'payload_sha256': sha(content),
                            'adaptations': adaptations}
    for package in ('src', 'scripts'):
        files.setdefault(package + '/__init__.py', b'')
    assets = {
        'nested_config': NESTED/'config.json',
        'nested_gpu_recipes': NESTED/'gpu_recipes.json',
        'nested_cpu_recipes': NESTED.parent/'20260908_nested_seven_producers_r01/cpu_recipes.json',
        **{f'full_{k}': FULL/f'{v}.json' for k, v in {
            'common_config': 'config', 'cpu_config': 'cpu_config', 'gpu_config': 'gpu_config',
            'cpu_recipes': 'cpu_recipes', 'gpu_recipes': 'gpu_recipes',
            'meta_config': 'meta_config', 'export_config': 'export_config'}.items()},
        'folds': ROOT/'experiments/tabular/models/models_stat_v1/folds.csv',
        'submission_template': ROOT/'data/submission.csv',
        'test_ids': ROOT/'data/test.csv',
    }
    manifest = {'schema': 'stack7_colab_source_assets_v1', 'sources': SOURCES,
                'historical_leader_id': FULL.name, 'historical_nested_id': NESTED.name,
                'historical_lb': 14.59367, 'historical_lb_role': 'user-reported, not a rerun result',
                'full_jobs': {}}
    for key, path in assets.items():
        name = key + path.suffix
        files['assets/stack7/' + name] = path.read_bytes()
        manifest[key] = name
    manifest['meta_config'] = manifest['full_meta_config']
    schema = json.loads((ROOT/'experiments/baseline_and_other/models/models/catboost.json').read_text())['feature_names']
    if len(schema) != 87:
        raise ValueError('Expected historical raw 87 geometry schema')
    files['assets/stack7/geometry87_schema.json'] = encoded_json({'feature_names': schema})
    manifest['geometry87_schema'] = 'geometry87_schema.json'
    for source in SOURCES:
        name = 'jobs/full_' + source + '.json'
        files['assets/stack7/' + name] = (FULL/name).read_bytes()
        manifest['full_jobs'][source] = name
    # These are source schemas and split IDs, never learned predictions or task weights.
    files['assets/stack7/manifest.json'] = encoded_json(manifest)
    packages = ['numpy', 'pandas', 'Pillow', 'scikit-learn', 'scipy', 'torch', 'torchvision',
                'timm', 'iterative-stratification', 'catboost', 'tqdm', 'joblib',
                'huggingface-hub', 'safetensors', 'networkx']
    versions = {p: importlib.metadata.version(p) for p in packages}
    files['requirements-colab.txt'] = ''.join(f'{k}=={v}\n' for k, v in versions.items()).encode()
    files['BUNDLE_MANIFEST.json'] = encoded_json({
        'schema': 'stack7_source_bundle_v1', 'run_id': RUN_ID,
        'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'sources': provenance, 'runtime_versions': versions,
        'runtime_version_role': 'Build environment snapshot; major ML versions also recorded by historical leader runtime.json.',
        'files': {name: sha(value) for name, value in sorted(files.items())},
        'trained_artifacts_included': False,
    })
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name, content in sorted(files.items()):
            info = zipfile.ZipInfo(name, date_time=(2026, 9, 10, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, content)
    return stream.getvalue(), files


def markdown(source):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': textwrap.dedent(source).strip() + '\n'}


def code(source, *, collapsed=False):
    return {'cell_type': 'code', 'metadata': {'cellView': 'form'} if collapsed else {},
            'execution_count': None, 'outputs': [], 'source': textwrap.dedent(source).strip() + '\n'}


def notebook_cells(payload):
    # Stage calls are intentionally small; their entire readable Python source is embedded below.
    return [
        markdown('''
        # Stack7 — полный цикл текущего лидера LB 14.59367

        Самостоятельный запуск в Colab: исходные PNG/NPZ → геометрия и замороженные
        дескрипторы → обучение с nested-валидацией → refit всех семи компонентов
        на 8 964 объектах → метамодель → `submission.csv` для 669 объектов.

        **14.59367 — исторический результат существующего submission, сообщённый пользователем.**
        Этот новый запуск заново обучает модели; тот же LB и побайтовое совпадение не гарантируются.
        Историческая nested-оценка: **14.252818**. Здесь она будет вычислена заново.

        Весь код, рецепты и исходное разбиение встроены в этот `.ipynb`.
        Приватный репозиторий, наши обученные веса, OOF и готовые прогнозы не нужны.
        Нужны исходные данные организатора и доступ в интернет для публичных pretrained-весов.

        | Компонент | Рецепт одного обучения |
        |---|---|
        | SigLIP SO400M, 384 px | 40 эпох warm head, 3 эпохи частичного fine-tuning |
        | DINOv2 Base, 336 px | 40 эпох warm head, 3 эпохи частичного fine-tuning |
        | CatBoost stat_current | Все заявленные статистические признаки, 800 итераций |
        | ConvNeXt Tiny / Small / Base | Три отдельных источника, по 8 эпох |
        | CatBoost convnext_geometry | 87 исходных признаков, 1 200 итераций |

        Все нейросети используют **6 исходных ракурсов**. После семи источников —
        отдельная логистическая метамодель для каждой из 11 меток.
        ''') ,
        markdown('''
        ## Ресурсы и продолжение

        Выберите в Colab GPU runtime. Полный протокол включает **84 nested-обучения
        и 7 полных refit**, а не только семь моделей. Он может потребовать нескольких
        сессий. Локально прежний full refit занимал около 3.1 часа; это не оценка времени T4.

        Архив данных — около 27 ГБ, распакованные данные — ещё около 28 ГБ;
        дополнительно нужны публичные веса, признаки и checkpoints. Подготовьте
        не менее 80 ГБ свободного места и достаточную квоту Drive.
        Сохраняйте рабочий каталог в Drive. Завершённые задания проверяются перед
        повторным использованием; прерванное задание повторяется с начала, уже завершённые — сохраняются.
        Не запускайте два процесса обучения в одном рабочем каталоге.
        ''') ,
        code('''
        # Настройки. Для нового независимого эксперимента укажите новое имя RUN_NAME.
        USE_GOOGLE_DRIVE = True
        RUN_NAME = "stack7_lb1459367_reproduction_v1"
        RAW_ARCHIVE = ""  # Необязательно: существующий .tar/.tar.gz в Drive или /content.
        RAW_DATA_DIR = ""  # Необязательно: распакованная папка с train/, test/, train.csv.
        DOWNLOAD_ORGANIZER_DATA = True  # Используется только если оба пути выше пустые.
        CPU_WORKERS = 2
        ''') ,
        code('''
        from pathlib import Path
        import os, sys, json, subprocess, hashlib, shutil
        if USE_GOOGLE_DRIVE:
            from google.colab import drive
            drive.mount('/content/drive')
            WORK = Path('/content/drive/MyDrive') / RUN_NAME
        else:
            WORK = Path('/content') / RUN_NAME
        WORK.mkdir(parents=True, exist_ok=True)
        SOURCE = Path('/content/stack7_source')
        SOURCE.mkdir(parents=True, exist_ok=True)
        print('Рабочий каталог:', WORK)
        print('Без Drive файлы /content теряются при удалении runtime.')
        ''') ,
        markdown('''
        ## Встроенный исходный код

        Следующая свёрнутая ячейка распаковывает исходники. Их можно читать и менять
        в `/content/stack7_source/scripts` и `src`; изменение после начала обучения
        нарушит закреплённые hashes, поэтому новый рецепт требует нового RUN_NAME.
        ''') ,
        code(f'''# @title Распаковать исходный код и проверить SHA256
import base64, io, zipfile
PAYLOAD_SHA256 = {sha(payload)!r}
PAYLOAD_B64 = {base64.b64encode(payload).decode()!r}
_payload = base64.b64decode(PAYLOAD_B64)
assert hashlib.sha256(_payload).hexdigest() == PAYLOAD_SHA256, 'Повреждён payload'
with zipfile.ZipFile(io.BytesIO(_payload)) as _zip:
    for _member in _zip.infolist():
        _target = (SOURCE / _member.filename).resolve()
        if not _target.is_relative_to(SOURCE.resolve()):
            raise ValueError('Недопустимый путь в payload')
        _bytes = _zip.read(_member)
        if _target.exists() and _target.read_bytes() != _bytes:
            raise RuntimeError(f'В SOURCE изменён файл: {{_target}}. Используйте новый каталог исходников.')
        _target.parent.mkdir(parents=True, exist_ok=True)
        _target.write_bytes(_bytes)
_manifest = json.loads((SOURCE/'BUNDLE_MANIFEST.json').read_text())
for _name, _hash in _manifest['files'].items():
    assert hashlib.sha256((SOURCE/_name).read_bytes()).hexdigest() == _hash, _name
print('Код проверен:', len(_manifest['files']), 'файлов; обученных артефактов нет.')''', collapsed=True),
        code('''
        # Python 3.12.11 и закреплённые версии в отдельной среде, без конфликта с kernel Colab.
        ENV = Path('/content/stack7_python')
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet', 'uv==0.8.13'], check=True)
        if not (ENV/'bin/python').exists():
            subprocess.run([sys.executable, '-m', 'uv', 'venv', '--python', '3.12.11', str(ENV)], check=True)
        PYTHON = str(ENV/'bin/python')
        subprocess.run([sys.executable, '-m', 'uv', 'pip', 'install', '--python', PYTHON,
                        '-r', str(SOURCE/'requirements-colab.txt')], check=True)
        os.environ['PYTHONPATH'] = str(SOURCE) + os.pathsep + str(SOURCE/'scripts')
        def run_script(script, *args):
            command = [PYTHON, str(SOURCE/'scripts'/script), *map(str, args)]
            subprocess.run(command, cwd=SOURCE, check=True)
        subprocess.run([PYTHON, '-c',
            'import torch; print(torch.__version__); assert torch.cuda.is_available(), "Выберите GPU runtime"; '
            'print(torch.cuda.get_device_name(0))'], check=True)
        ''') ,
        markdown('''
        ## Исходные данные и предобработка

        Метки берутся только из `train.csv`. Test содержит только ID. Для каждого
        ID обязательны PNG с шестью видами и NPZ с мешем. Предобработка не исправляет
        геометрию и не создаёт фиктивные признаки для отсутствующих объектов.
        ''') ,
        code('''
        # Получение исходного архива. Можно задать RAW_ARCHIVE/RAW_DATA_DIR в настройках.
        # После смены runtime используем уже распакованные данные из Drive.
        saved_state = WORK/'preprocess_state.json'
        if not RAW_ARCHIVE and not RAW_DATA_DIR and saved_state.exists():
            previous_data = json.loads(saved_state.read_text()).get('stages', {}).get('data', {})
            previous_root = previous_data.get('data_root')
            if previous_root and (Path(previous_root)/'train.csv').is_file():
                RAW_DATA_DIR = previous_root
                print('Повторно используем raw из Drive; целостность будет проверена:', RAW_DATA_DIR)
        if not RAW_ARCHIVE and not RAW_DATA_DIR:
            if not DOWNLOAD_ORGANIZER_DATA:
                raise ValueError('Укажите RAW_ARCHIVE или RAW_DATA_DIR')
            RAW_ARCHIVE = '/content/AIC_data.tar'
            url = 'https://rndml-team-xr.obs.ru-moscow-1.hc.sbercloud.ru/mazurov/AIC_data.tar'
            expected_archive_bytes = 28619601920  # Размер проверенного архива организатора.
            if not (Path(RAW_ARCHIVE).exists() and Path(RAW_ARCHIVE).stat().st_size == expected_archive_bytes):
                subprocess.run(['curl', '-L', '--fail', '--retry', '8', '--continue-at', '-',
                                '--output', RAW_ARCHIVE, url], check=True)
                assert Path(RAW_ARCHIVE).stat().st_size == expected_archive_bytes, 'Архив скачан не полностью или изменён'
        ''') ,
        code('''
        # Интерфейс этапов приведён в исходном colab_stack7_preprocess.py.
        prepare_args = ['--work-root', str(WORK), '--workers', str(CPU_WORKERS),
                        '--gpu-recipes', str(SOURCE/'assets/stack7/nested_gpu_recipes.json'),
                        '--test-ids', str(SOURCE/'assets/stack7/test_ids.csv')]
        if RAW_ARCHIVE:
            prepare_args += ['--archive', RAW_ARCHIVE]
        if RAW_DATA_DIR:
            prepare_args += ['--raw-root', RAW_DATA_DIR]
        run_script('colab_stack7_preprocess.py', 'all', *prepare_args)
        ''') ,
        code('''
        state = json.loads((WORK/'preprocess_state.json').read_text())['stages']
        gpu_recipes = json.loads((SOURCE/'assets/stack7/nested_gpu_recipes.json').read_text())['recipes']
        pipeline = {
            'work_root': str(WORK), 'assets_root': str(SOURCE/'assets/stack7'),
            'data_root': state['data']['data_root'],
            'train_labels': str(Path(state['data']['data_root'])/'train.csv'),
            'test_ids': str(SOURCE/'assets/stack7/test_ids.csv'), 'python': PYTHON,
            'pretrained_weights': {s: state['weights']['paths'][r['backbone']] for s, r in gpu_recipes.items()},
            'descriptor_caches': {
                'siglip_current': str(WORK/'descriptor_cache/siglip2_so400m384'),
                'dino_current': str(WORK/'descriptor_cache/dinov2_b336')},
            'split_seed': 20260908,
        }
        PIPELINE_CONFIG = WORK/'pipeline_config.json'
        if PIPELINE_CONFIG.exists():
            assert json.loads(PIPELINE_CONFIG.read_text()) == pipeline, 'Настройки существующего запуска изменены'
        else:
            PIPELINE_CONFIG.write_text(json.dumps(pipeline, indent=2) + '\\n')
        def stage(name, *args):
            run_script('colab_stack7_pipeline.py', name, '--config', PIPELINE_CONFIG, *args)
        ''') ,
        markdown('''
        ## Nested-валидация семи компонентов

        В каждом из трёх outer folds: inner OOF для обучения 11 логистических
        метамоделей; отдельная calibration-часть для порогов и связи quality с
        дефектами; held-часть только для оценки. Объект целиком принадлежит одному
        fold — его шесть ракурсов не разделяются.

        Формула локального scorer: `10 × F1(quality=1) + 10 × weighted F1(10 defects)`.
        Все настройки и epochs фиксированы до просмотра outer-held результатов.
        Разбиение историческое: это повтор прежнего протокола, а не новый внешний holdout.
        ''') ,
        code('''
        stage('configure')
        stage('nested-cpu')
        ''') ,
        code('''
        stage('nested-gpu')
        # Для ограниченного запуска можно вместо строки выше:
        # stage('nested-gpu', '--limit', 1)
        # Повторяйте до завершения всех GPU-заданий, затем выполняйте оценку.
        ''') ,
        code('''
        stage('nested-evaluate')
        result_file = WORK/'training/nested/evaluation/results.json'
        result = json.loads(result_file.read_text())
        from IPython.display import Markdown, display
        table = ['| Метод | Score / 20 | F1 quality | Weighted F1 defects |', '|---|---:|---:|---:|']
        for name, values in result['pooled'].items():
            metrics = values['metrics']
            table.append(f"| {name} | {metrics['score']:.6f} | {metrics['quality_f1']:.6f} | {metrics['artefacts_f1']:.6f} |")
        display(Markdown('\\n'.join(table)))
        print('Полные результаты и per-label метрики:', result_file)
        ''') ,
        markdown('''
        ## Full refit и submission

        Только после завершения nested-валидации все семь базовых источников
        обучаются на **всех 8 964 объектах**. Финальные метамодели обучаются на
        полном base-OOF. Их crossfit используется для deployment-калибровки;
        её внутренний score **не считается новой независимой оценкой**.

        Сохранённые checkpoints проходят независимый inference replay без test-меток.
        На выходе — 669 строк в исходном порядке: `item_id`, 10 дефектов и `quality`.
        ''') ,
        code('''
        stage('prepare-refit')
        stage('refit-cpu')
        ''') ,
        code('''
        stage('refit-gpu')
        # Можно обучать по одному источнику: stage('refit-gpu', '--source', 'siglip_current')
        ''') ,
        code('''
        stage('export')
        ''') ,
        code('''
        completion = json.loads((WORK/'training/refit/pipeline_complete.json').read_text())
        assert completion['status'] == 'completed'
        submission = Path(completion['submission'])
        assert hashlib.sha256(submission.read_bytes()).hexdigest() == completion['submission_sha256']
        print('Submission:', submission)
        print('SHA256:', hashlib.sha256(submission.read_bytes()).hexdigest())
        from google.colab import files
        files.download(str(submission))
        ''') ,
        markdown('''
        ## Что сохраняется

        В WORK остаются hashes исходных данных и кода, actual configs, immutable
        split/job manifests, логи, checkpoints, outer-held результаты, метамодель,
        калибровка и проверенный CSV. После обрыва подключите тот же Drive, оставьте
        прежний RUN_NAME и выполните ячейки заново: завершённые этапы проверяются и
        переиспользуются. Неполный fit повторяется с начала.

        Не называйте исторический LB результатом этого нового запуска.
        Итоговая локальная оценка появится только после завершения всех nested fits;
        LB нового CSV можно узнать только после его загрузки на платформу.
        ''') ,
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT/'notebooks/stack7_lb1459367_colab.ipynb')
    args = parser.parse_args()
    payload, files = build_payload()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    helper = Path('/mnt/c/Users/doly2/.codex/skills/jupyter-notebook/scripts/new_notebook.py')
    if not args.output.exists():
        subprocess.run([sys.executable, str(helper), '--kind', 'experiment', '--title',
                        'Stack7 — independent Colab training', '--out', str(args.output)], check=True)
    notebook = json.loads(args.output.read_text())
    notebook['cells'] = notebook_cells(payload)
    for index, cell in enumerate(notebook['cells']):
        cell['id'] = f'stack7-{index:02d}'
    notebook['metadata'].update({'accelerator': 'GPU', 'colab': {'name': args.output.name,
        'provenance': []}, 'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}})
    args.output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n')
    zip_path = args.output.with_name('stack7_lb1459367_source.zip')
    zip_path.write_bytes(payload)
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT/'BUILD_MANIFEST.json').write_bytes(encoded_json({
        'notebook': str(args.output.relative_to(ROOT)), 'notebook_sha256': sha(args.output.read_bytes()),
        'source_zip': str(zip_path.relative_to(ROOT)), 'source_zip_sha256': sha(payload),
        'file_count': len(files), 'payload_bytes': len(payload),
        'source_files': json.loads(files['BUNDLE_MANIFEST.json'])['sources'],
        'trained_artifacts_included': False}))
    print(json.dumps({'notebook': str(args.output), 'payload_bytes': len(payload), 'files': len(files)}))


if __name__ == '__main__':
    main()
