"""Bounded small-file Colab OOF collector; Contents GET only, never kernel cells."""
import argparse
import base64
import csv
import datetime
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
from urllib.parse import quote


def verifier_python():
    # Preserve the virtualenv entry point; resolving its symlink loses pyvenv.cfg.
    return str(Path('.venv/bin/python').absolute())

def fetch_small(http, session, remote_path, metadata_only=False):
    import requests
    response = None
    try:
        response = http.get(session.url.rstrip('/') + '/api/contents/' + quote(remote_path.strip('/'), safe='/'),
                            params={'authuser': '0', 'colab-runtime-proxy-token': session.token,
                                    'content': '0' if metadata_only else '1'},
                            timeout=(5, 12), stream=True)
        if response.status_code != 200:
            return {'ok': False, 'error': 'not_yet_present' if response.status_code == 404 else 'http_status',
                    'status_code': response.status_code}
        chunks, total = [], 0
        for chunk in response.iter_content(chunk_size=65536):
            total += len(chunk)
            if total > 4 * 1024 * 1024:
                return {'ok': False, 'error': 'response_too_large'}
            chunks.append(chunk)
        data = json.loads(b''.join(chunks))
        if data.get('type') != 'file':
            return {'ok': False, 'error': 'not_a_file'}
        result = {'ok': True, 'last_modified': data.get('last_modified'), 'size': data.get('size')}
        if metadata_only:
            return result
        if data.get('format') == 'base64':
            content = base64.b64decode(data['content'], validate=True)
        elif data.get('format') == 'text':
            content = data['content'].encode('utf-8')
        else:
            return {'ok': False, 'error': 'unsupported_content_format'}
        if len(content) > 2 * 1024 * 1024:
            return {'ok': False, 'error': 'file_too_large'}
        return {**result, 'bytes': content}
    except requests.Timeout:
        return {'ok': False, 'error': 'transport_timeout'}
    except requests.ConnectionError:
        return {'ok': False, 'error': 'transport_connection_error'}
    except requests.RequestException:
        return {'ok': False, 'error': 'transport_request_error'}
    except Exception:
        return {'ok': False, 'error': 'response_decode_error'}
    finally:
        if response is not None:
            response.close()


def validate_csv_header(content):
    from_columns = ['abstract', 'artifacts', 'intersection', 'lowpoly', 'noisy', 'open', 'partial', 'scale', 'set', 'simple', 'quality']
    expected = ['item_id'] + ['p_OUTPUT:' + name for name in from_columns]
    reader = csv.reader(io.StringIO(content.decode('utf-8')))
    if next(reader, None) != expected:
        raise ValueError('Unexpected OOF CSV columns')


def verify_local(directory):
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[key] = '2'
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import numpy as np
    import pandas as pd
    from src.config import TARGET_COLUMNS
    from src.metrics import optimize_quality_blend
    directory = Path(directory)
    history = json.loads((directory / 'history.json').read_text())
    config = json.loads((directory / 'config.json').read_text())
    if not history or [r['epoch'] for r in history] != list(range(1, len(history) + 1)) or len(history) > 3:
        raise ValueError('Invalid contiguous epoch history')
    if not str(config.get('head', '')).endswith('/fold_0.pt') or config.get('smoke_steps', 0):
        raise ValueError('Unexpected training config')
    content = (directory / 'oof_image_fold_0.csv').read_bytes()
    validate_csv_header(content)
    p = pd.read_csv(io.BytesIO(content), dtype={'item_id': str}).set_index('item_id')
    labels = pd.read_csv('data/AIC_data/train.csv', dtype={'item_id': str}).set_index('item_id')
    folds = pd.read_csv('models/folds.csv', dtype={'item_id': str}).set_index('item_id')
    ids = folds.index[folds.fold == 0]
    if not p.index.is_unique or set(p.index) != set(ids):
        raise ValueError('OOF IDs differ from exact fold0')
    values = p.loc[ids, ['p_' + c for c in TARGET_COLUMNS]].to_numpy()
    if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
        raise ValueError('Invalid probabilities')
    metrics = optimize_quality_blend(labels.loc[ids, TARGET_COLUMNS].to_numpy(), values)[-1]
    best = max(history, key=lambda row: row['metrics']['score'])
    if abs(metrics['score'] - best['metrics']['score']) > 1e-7:
        raise ValueError('OOF/history selection race or inconsistent artifacts')
    print(json.dumps({'rows': len(ids), 'completed_epochs': len(history), 'selected_best_epoch': best['epoch'],
                      'same_rows_tuned': metrics, 'training_complete': len(history) == int(config.get('epochs', 3))}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--session', default='single19-ui')
    parser.add_argument('--output-root', default='outputs/single19_colab_ui_snapshots')
    parser.add_argument('--report', default='reports/single19_colab_ui_oof_probe.json')
    parser.add_argument('--verify-dir')
    parser.add_argument('--skip-known-history', action='store_true')
    parser.add_argument('--fresh-proxy', action='store_true', help='Resolve current assignment token only in memory')
    args = parser.parse_args()
    if args.verify_dir:
        verify_local(args.verify_dir)
        return 0
    import requests
    from colab_cli.common import state
    logging.disable(logging.CRITICAL)
    def deadline(*unused):
        raise TimeoutError('Collector wall deadline')
    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(85)
    result = {'session': args.session, 'observed_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'method': 'Bounded read-only Contents GET; no kernel execution or weight download', 'files': {}, 'snapshot_saved': False}
    try:
        if args.fresh_proxy:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
            from scripts.single19_colab_fresh_proxy import resolve_fresh_proxy
            session, diagnostics = resolve_fresh_proxy(args.session)
            result['proxy_resolution'] = diagnostics
        else:
            session = state.store.get(args.session)
            if session is None:
                raise ValueError('Named session missing')
        root = '/content/single19_aug/result/'
        with requests.Session() as http, tempfile.TemporaryDirectory(prefix='single19-small-oof-') as temporary:
            temp = Path(temporary)
            downloaded = {}
            for name in ('history.json', 'config.json', 'oof_image_fold_0.csv'):
                item = fetch_small(http, session, root + name)
                result['files'][name] = {k: v for k, v in item.items() if k != 'bytes'}
                if not item['ok']:
                    result['state'] = 'pending_or_transport_unavailable'
                    break
                if name == 'history.json' and args.skip_known_history:
                    digest = hashlib.sha256(item['bytes']).hexdigest()
                    known = False
                    for previous in Path(args.output_root).glob('*/snapshot.json'):
                        try:
                            metadata = json.loads(previous.read_text())
                            known = metadata.get('sha256', {}).get('history.json') == digest
                        except (OSError, ValueError):
                            continue
                        if known:
                            result.update(state='already_verified_history', previous_snapshot=str(previous.parent))
                            break
                    if known:
                        break
                downloaded[name] = item
                (temp / name).write_bytes(item['bytes'])
            else:
                # Preserve fetched bytes even when a writer race or verifier rejects acceptance.
                raw_root = Path('outputs/single19_colab_ui_raw_snapshots')
                raw_root.mkdir(parents=True, exist_ok=True)
                raw_name = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
                raw_destination = raw_root / raw_name
                with tempfile.TemporaryDirectory(prefix='.pending-', dir=raw_root) as pending:
                    stage = Path(pending)
                    raw_meta = {'state': 'unverified_raw_capture', 'observed_at': result['observed_at'],
                                'files': result['files'], 'sha256': {}}
                    for filename, data in downloaded.items():
                        (stage / filename).write_bytes(data['bytes'])
                        (stage / filename).chmod(0o444)
                        raw_meta['sha256'][filename] = hashlib.sha256(data['bytes']).hexdigest()
                    (stage / 'snapshot.json').write_text(json.dumps(raw_meta, indent=2) + '\n')
                    (stage / 'snapshot.json').chmod(0o444)
                    stage.rename(raw_destination)
                result['raw_snapshot'] = str(raw_destination)
                # Fetch history again and OOF metadata to detect a concurrent writer.
                second = fetch_small(http, session, root + 'history.json')
                oof_meta = fetch_small(http, session, root + 'oof_image_fold_0.csv', metadata_only=True)
                if not second['ok'] or second['bytes'] != downloaded['history.json']['bytes'] or not oof_meta['ok']:
                    raise ValueError('History changed or recheck unavailable')
                if any(oof_meta.get(k) != downloaded['oof_image_fold_0.csv'].get(k) for k in ('size', 'last_modified')):
                    raise ValueError('OOF changed during collection')
                verify = subprocess.run([verifier_python(), str(Path(__file__).resolve()),
                                         '--verify-dir', str(temp)], capture_output=True, text=True, timeout=25)
                if verify.returncode:
                    result['state'] = 'inconsistent_or_incomplete_artifacts'
                    result['verification_failed'] = True
                    result['verification_returncode'] = verify.returncode
                    allowed = ['Invalid contiguous epoch history', 'Unexpected training config', 'Unexpected OOF CSV columns', 'OOF IDs differ from exact fold0', 'Invalid probabilities', 'OOF/history selection race or inconsistent artifacts']
                    result['verification_known_errors'] = [message for message in allowed if message in verify.stderr]
                else:
                    result['verification'] = json.loads(verify.stdout)
                    output = Path(args.output_root)
                    output.mkdir(parents=True, exist_ok=True)
                    name = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
                    destination = output / name
                    with tempfile.TemporaryDirectory(prefix='.pending-', dir=output) as pending:
                        stage = Path(pending)
                        result['sha256'] = {}
                        for filename, data in downloaded.items():
                            (stage / filename).write_bytes(data['bytes'])
                            (stage / filename).chmod(0o444)
                            result['sha256'][filename] = hashlib.sha256(data['bytes']).hexdigest()
                        result.update(snapshot_saved=True, state='consistent_snapshot', snapshot=str(destination))
                        (stage / 'snapshot.json').write_text(json.dumps(result, indent=2) + '\n')
                        (stage / 'snapshot.json').chmod(0o444)
                        stage.rename(destination)
    except Exception as error:
        # Never stringify network/process exceptions: they can contain secret URLs.
        result['state'] = 'bounded_probe_failed'
        result['snapshot_saved'] = False
        result['error_type'] = type(error).__name__
    finally:
        signal.alarm(0)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
    return 0 if result.get('snapshot_saved') else 2


if __name__ == '__main__':
    raise SystemExit(main())
