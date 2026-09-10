#!/usr/bin/env python3
"""Independently inspect a source-only Stack7 ZIP and isolated module imports.

This auditor does not execute notebook cells, install dependencies, download
weights, train models, or certify a leaderboard reproduction. Import smoke is
explicit and runs named bundled modules with the auditor's Python environment.
"""
from __future__ import annotations

import argparse
import ast
import base64
import csv
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import stat
import subprocess
import sys
import tempfile
import zipfile


BINARY_ASSETS = {'.npy', '.npz', '.pt', '.pth', '.ckpt', '.bin', '.cbm', '.joblib', '.pkl',
                 '.pickle', '.safetensors', '.onnx', '.h5', '.hdf5', '.parquet'}
LOCAL_PREFIXES = ('/home/lockr/', '/mnt/c/Users/', 'C:\\Users\\')


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_zip(path: Path) -> dict[str, bytes]:
    """Reject ambiguous names and traversal before any extraction."""
    files = {}
    with zipfile.ZipFile(path) as archive:
        for member in archive.infolist():
            name = member.filename
            parts = PurePosixPath(name)
            if (parts.is_absolute() or '..' in parts.parts or '\\' in name
                    or (parts.parts and ':' in parts.parts[0])):
                raise ValueError('Unsafe ZIP member: ' + name)
            if stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError('Symlink ZIP member: ' + name)
            if member.is_dir():
                continue
            if name in files:
                raise ValueError('Duplicate ZIP member: ' + name)
            files[name] = archive.read(member)
    if not files:
        raise ValueError('Empty bundle')
    return files


def module_name(name: str) -> str:
    parts = PurePosixPath(name).with_suffix('').parts
    if parts[-1] == '__init__':
        parts = parts[:-1]
    return '.'.join(parts)


def audit_files(files: dict[str, bytes]) -> dict:
    errors, warnings, imports, external, absolute, script_refs = [], [], [], set(), [], []
    python_files = {name: data for name, data in files.items() if name.endswith('.py')}
    modules = {module_name(name): name for name in python_files}
    packages = {'src', 'scripts'}
    if 'BUNDLE_MANIFEST.json' in files:
        try:
            manifest = json.loads(files['BUNDLE_MANIFEST.json'])
            for name, record in manifest.get('sources', {}).items():
                if name not in files or sha(files[name]) != record['payload_sha256']:
                    errors.append('Bundle manifest source binding mismatch: ' + name)
        except (KeyError, TypeError, ValueError) as exc:
            errors.append('Invalid bundle manifest: ' + str(exc))

    def present(module):
        return module in modules or any(m.startswith(module + '.') for m in modules)

    def record(module, source, line, kind):
        if not module:
            return
        sibling = str(PurePosixPath(source).parent / (module.replace('.', '/') + '.py'))
        if module.split('.')[0] not in packages and sibling in files:
            module = module_name(sibling)
            kind += ' (script-local absolute import)'
        local = module.split('.')[0] in packages
        if local:
            imports.append({'source': source, 'line': line, 'module': module, 'kind': kind})
            if not present(module):
                errors.append(f'Missing local import {module} at {source}:{line}')
        else:
            external.add(module.split('.')[0])

    for name, data in files.items():
        if PurePosixPath(name).suffix.lower() in BINARY_ASSETS:
            errors.append('Source-only bundle contains a model/array asset: ' + name)
        if name.endswith('.csv'):
            try:
                rows = csv.reader(io.StringIO(data.decode('utf-8-sig')))
                header = next(rows, [])
                if any(h.startswith('OUTPUT:') for h in header):
                    warnings.append('CSV contains target-named columns; inspect template versus labels: ' + name)
            except (UnicodeError, csv.Error) as exc:
                errors.append(f'Invalid CSV {name}: {exc}')
        if name.endswith(('.json', '.py', '.md', '.txt')):
            try:
                text = data.decode('utf-8')
            except UnicodeError:
                errors.append('Non-UTF8 text member: ' + name)
                continue
            for lineno, line in enumerate(text.splitlines(), 1):
                if any(prefix in line for prefix in LOCAL_PREFIXES):
                    absolute.append({'source': name, 'line': lineno, 'text': line[:400]})
        if name not in python_files:
            continue
        try:
            tree = ast.parse(data.decode('utf-8'), filename=name)
        except (SyntaxError, UnicodeError) as exc:
            errors.append(f'Cannot parse {name}: {exc}')
            continue
        current = module_name(name)
        package = current if name.endswith('/__init__.py') else current.rpartition('.')[0]
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    record(alias.name, name, node.lineno, 'import')
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    base = package.split('.') if package else []
                    if node.level > len(base):
                        errors.append(f'Invalid relative import at {name}:{node.lineno}')
                        continue
                    module = '.'.join(base[:len(base) - node.level + 1] + ([node.module] if node.module else []))
                else:
                    module = node.module or ''
                record(module, name, node.lineno, 'from')
                # from src import missing_module has no module qualifier to check.
                if module in packages or (module in modules and modules[module].endswith('/__init__.py')):
                    for alias in node.names:
                        if alias.name != '*' and not present(module + '.' + alias.name):
                            init = files.get(modules.get(module, ''), b'')
                            if not init:
                                errors.append(f'Missing package member {module}.{alias.name} at {name}:{node.lineno}')
            elif isinstance(node, ast.Call):
                func = node.func
                dynamic = isinstance(func, ast.Name) and func.id == '__import__'
                dynamic |= isinstance(func, ast.Attribute) and func.attr == 'import_module'
                if dynamic and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    record(node.args[0].value, name, node.lineno, 'dynamic literal')
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                value = node.value
                if value.startswith('scripts/') and value.endswith('.py') and '\n' not in value:
                    script_refs.append({'source': name, 'line': node.lineno, 'path': value, 'present': value in files})
                    if value not in files:
                        warnings.append(f'Script path literal absent from bundle: {value} ({name}:{node.lineno}); may be optional or provenance-only')
    if not python_files:
        errors.append('No Python sources in bundle')
    return {'errors': sorted(set(errors)), 'warnings': sorted(set(warnings)),
            'python_modules': sorted(modules), 'local_imports': imports,
            'external_import_roots': sorted(external), 'absolute_local_references': absolute,
            'script_path_literals': script_refs}


def notebook_check(path: Path, bundle_bytes: bytes) -> dict:
    notebook = json.loads(path.read_text())
    errors, warnings, python_cells = [], [], 0
    payload_values = {}
    for number, cell in enumerate(notebook.get('cells', [])):
        if cell.get('cell_type') != 'code':
            continue
        source = cell.get('source', '')
        source = ''.join(source) if isinstance(source, list) else source
        if cell.get('outputs'):
            warnings.append(f'Code cell {number} contains outputs; inspect for stale measured claims')
        if any(line.lstrip().startswith(('!', '%')) for line in source.splitlines()):
            warnings.append(f'Code cell {number} contains IPython syntax; not Python-AST checked')
            continue
        try:
            tree = ast.parse(source, filename=f'notebook_cell_{number}')
            python_cells += 1
            for node in ast.walk(tree):
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name) and target.id in ('PAYLOAD_B64', 'PAYLOAD_SHA256'):
                            if target.id in payload_values:
                                errors.append('Repeated payload assignment: ' + target.id)
                            try:
                                payload_values[target.id] = ast.literal_eval(node.value)
                            except (ValueError, TypeError):
                                errors.append('Payload assignment must be a literal: ' + target.id)
        except SyntaxError as exc:
            errors.append(str(exc))
    if set(payload_values) != {'PAYLOAD_B64', 'PAYLOAD_SHA256'}:
        errors.append('Notebook must contain literal PAYLOAD_B64 and PAYLOAD_SHA256')
    else:
        try:
            embedded = base64.b64decode(payload_values['PAYLOAD_B64'], validate=True)
            if embedded != bundle_bytes or sha(embedded) != payload_values['PAYLOAD_SHA256']:
                errors.append('Embedded ZIP / supplied bundle / declared SHA256 mismatch')
        except (ValueError, TypeError) as exc:
            errors.append('Invalid base64 payload: ' + str(exc))
    return {'sha256': sha(path.read_bytes()), 'code_cells_parsed': python_cells,
            'errors': errors, 'warnings': warnings,
            'execution': 'not run; syntax and literal embedded ZIP binding checked'}


def import_smoke(files: dict[str, bytes], modules: list[str], python: str, timeout: int) -> dict:
    for module in modules:
        if not (module.replace('.', '/') + '.py' in files
                or module.replace('.', '/') + '/__init__.py' in files):
            raise ValueError('Requested import is not bundled: ' + module)
    with tempfile.TemporaryDirectory(prefix='stack7_bundle_audit_') as directory:
        root = Path(directory)
        for name, data in files.items():
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        program = '''
import importlib,json,os,pathlib,sys
root=pathlib.Path(sys.argv[1]).resolve()
sys.path.insert(0,str(root))
done=[]
for name in json.loads(sys.argv[2]):
    module=importlib.import_module(name)
    origin=pathlib.Path(module.__file__).resolve()
    if not origin.is_relative_to(root):raise RuntimeError('Import escaped bundle: '+name+' '+str(origin))
    done.append({'module':name,'relative_origin':str(origin.relative_to(root))})
escaped=[]
for name,module in list(sys.modules.items()):
    if name.split('.')[0] in ('src','scripts') and getattr(module,'__file__',None):
        if not pathlib.Path(module.__file__).resolve().is_relative_to(root):escaped.append(name)
if escaped:raise RuntimeError('Transitive imports escaped bundle: '+repr(escaped))
print(json.dumps({'passed':True,'imports':done,'cwd_is_isolated':pathlib.Path.cwd()==root}))
'''
        env = dict(os.environ)
        env.pop('PYTHONPATH', None)
        env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1',
                   PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='')
        proc = subprocess.run([python, '-I', '-c', program, str(root), json.dumps(modules)],
                              cwd=root, env=env, capture_output=True, text=True, timeout=timeout)
        return {'passed': proc.returncode == 0, 'returncode': proc.returncode,
                'stdout': proc.stdout[-12000:], 'stderr': proc.stderr[-12000:],
                'modules_requested': modules,
                'limitations': 'Isolated source tree with existing interpreter packages; not a clean Colab dependency installation; no training or GPU execution.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--notebook', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--import-module', action='append', default=[])
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--timeout', type=int, default=120)
    args = parser.parse_args()
    result = {'auditor_sha256': sha(Path(__file__).read_bytes()), 'status': 'failed',
              'bundle': str(args.bundle), 'limitations': ['No notebook execution or full Colab training performed.',
              'Static import checks cannot resolve nonliteral dynamic imports.',
              'Local absolute references and missing script path literals require review; they may be historical metadata.']}
    try:
        files = read_zip(args.bundle)
        result['bundle_sha256'] = sha(args.bundle.read_bytes())
        result['files'] = {name: {'bytes': len(data), 'sha256': sha(data)} for name, data in sorted(files.items())}
        result['static'] = audit_files(files)
        if args.notebook:
            result['notebook'] = notebook_check(args.notebook, args.bundle.read_bytes())
        if args.import_module and not result['static']['errors']:
            result['import_smoke'] = import_smoke(files, args.import_module, args.python, args.timeout)
        passed = not result['static']['errors'] and not result.get('notebook', {}).get('errors')
        passed &= result.get('import_smoke', {}).get('passed', not args.import_module)
        result['status'] = 'passed' if passed else 'failed'
    except Exception as exc:
        result['exception'] = {'type': type(exc).__name__, 'message': str(exc)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'status': result['status'], 'output': str(args.output),
                      'static_errors': result.get('static', {}).get('errors', []),
                      'exception': result.get('exception')}))
    return 0 if result['status'] == 'passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
